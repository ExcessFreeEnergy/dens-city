"""
dens-city: High-Performance Molecular Classical Density Functional Theory (cDFT) Platform.
Powered by pure tinygrad tensor operations, autograd variational optimization, and JIT compilation.
"""

import os

# Prevent premature Tinygrad HCQ device hang watchdog timeouts during heavy compilation / large polyatomic batches
os.environ.setdefault("HCQDEV_WAIT_TIMEOUT_MS", "300000")


def _patch_tinygrad_nv_overflow():
    try:
        from tinygrad.runtime.ops_nv import QMD

        if getattr(QMD.write, "_dens_city_nv_overflow_patched", False):
            return

        _orig_write = QMD.write

        def _safe_write(self, **kwargs):
            for k, val in kwargs.items():
                if k.upper() == "PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED" and isinstance(val, int):
                    kwargs[k] = val & 0xFFFFFFFF
            return _orig_write(self, **kwargs)

        setattr(_safe_write, "_dens_city_nv_overflow_patched", True)
        QMD.write = _safe_write
    except ImportError:
        pass


_patch_tinygrad_nv_overflow()


def _patch_tinygrad_nv_gpfifo_barrier():
    """Ensure WC gpfifo.ring and cmdq stores are flushed before updating gpfifo.gpput[0]."""
    try:
        import array

        from tinygrad.runtime.ops_nv import NVCommandQueue
        from tinygrad.runtime.support.system import System

        if getattr(NVCommandQueue._submit_to_gpfifo, "_dens_city_gpfifo_barrier_patched", False):
            return

        def _safe_submit_to_gpfifo(self, dev, gpfifo):
            if dev == self.binded_device:
                cmdq_addr = self.hw_page.va_addr
            else:
                cmdq_addr = dev.cmdq_allocator.alloc(len(self._q) * 4, 16)
                cmdq_wptr = (cmdq_addr - dev.cmdq_page.va_addr) // 4
                dev.cmdq[cmdq_wptr : cmdq_wptr + len(self._q)] = array.array("I", self._q)

            gpfifo.ring[gpfifo.put_value % gpfifo.entries_count] = (
                (cmdq_addr // 4 << 2) | (len(self._q) << 42) | (1 << 41)
            )
            System.memory_barrier()
            gpfifo.gpput[0] = (gpfifo.put_value + 1) % gpfifo.entries_count

            System.memory_barrier()
            dev.gpu_mmio[0x90 // 4] = gpfifo.token
            gpfifo.put_value += 1

        setattr(_safe_submit_to_gpfifo, "_dens_city_gpfifo_barrier_patched", True)
        NVCommandQueue._submit_to_gpfifo = _safe_submit_to_gpfifo
    except ImportError:
        pass


_patch_tinygrad_nv_gpfifo_barrier()

from tinygrad import Tensor

if not hasattr(Tensor, "training"):
    Tensor.training = False

from dens_city.cdft import KernelBuilder, TinyCDFT
from dens_city.utils.materials import Material
from dens_city.utils.mol2 import MaterialLoader
from dens_city.utils.pipeline import (
    MaterialPipelineResult,
    MaterialPipelineTask,
    PipelineStatus,
    process_material_task,
    save_flow_weights,
    write_xyz_trajectory,
)

__all__ = [
    "TinyCDFT",
    "Material",
    "MaterialLoader",
    "KernelBuilder",
    "MaterialPipelineTask",
    "MaterialPipelineResult",
    "PipelineStatus",
    "process_material_task",
    "write_xyz_trajectory",
    "save_flow_weights",
]
