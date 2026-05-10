#include <cuda_runtime.h>
#include <iostream>

int main() {
  int dev = 0;
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, dev);

  std::cout << "Name: " << prop.name << "\n";
  std::cout << "Compute capability: " << prop.major << "." << prop.minor << "\n";
  std::cout << "SMs: " << prop.multiProcessorCount << "\n";
  std::cout << "Warp size: " << prop.warpSize << "\n";
  std::cout << "Max threads / block: " << prop.maxThreadsPerBlock << "\n";
  std::cout << "Max threads / SM: " << prop.maxThreadsPerMultiProcessor << "\n";
  std::cout << "Max blocks / SM: " << prop.maxBlocksPerMultiProcessor << "\n";
  std::cout << "Regs / block: " << prop.regsPerBlock << "\n";
  std::cout << "Regs / SM: " << prop.regsPerMultiprocessor << "\n";
  std::cout << "Shared mem / block: " << prop.sharedMemPerBlock << " B\n";
  std::cout << "Shared mem / SM: " << prop.sharedMemPerMultiprocessor << " B\n";
  std::cout << "Max block dim: (" << prop.maxThreadsDim[0] << ", "
            << prop.maxThreadsDim[1] << ", " << prop.maxThreadsDim[2] << ")\n";
  std::cout << "Max grid dim:  (" << prop.maxGridSize[0] << ", "
            << prop.maxGridSize[1] << ", " << prop.maxGridSize[2] << ")\n";
  std::cout << "Global mem: " << (prop.totalGlobalMem >> 20) << " MiB\n";
  std::cout << "L2 cache: " << (prop.l2CacheSize >> 10) << " KiB\n";
  std::cout << "Memory bus width: " << prop.memoryBusWidth << " bits\n";
  return 0;
}
