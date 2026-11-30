#include <cuda.h>
#include <iostream>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <string>
#include <vector>

#ifndef BUFFERED
#define BUFFERED 0
#endif

// Prefetch each GPU's slice before timing, so Unified Memory migration
// is excluded from the measurement.
#ifndef PREFETCH
#define PREFETCH 0
#endif

// Each GPU keeps its slice (plus one halo cell per side) in device memory
// and only exchanges the boundary values with its neighbours each iteration.
#ifndef HALO
#define HALO 0
#endif

void check(CUresult err)
{
    if (err != CUDA_SUCCESS)
    {
        const char *msg;
        cuGetErrorString(err, &msg);
        std::cerr << msg << std::endl;
        std::exit(1);
    }
}

int main(int argc, char **argv)
{
    int n = argc > 1 ? std::stoi(argv[1]) : 8;
    int k = argc > 2 ? std::stoi(argv[2]) : 2;

    int num_gpus = argc > 3 ? std::stoi(argv[3]) : 2;
    int count = n / num_gpus;
    int threads = 256;
    int blocks = (count + threads - 1) / threads;

    std::vector<CUdevice> devices(num_gpus);
    std::vector<CUcontext> contexts(num_gpus);
    std::vector<CUmodule> modules(num_gpus);
    std::vector<CUfunction> kernels(num_gpus);

    std::vector<CUdeviceptr> buffers(num_gpus);
    std::vector<CUdeviceptr> cur(num_gpus), nxt(num_gpus);

    check(cuInit(0));

    for (int g = 0; g < num_gpus; g++)
    {
        check(cuDeviceGet(&devices[g], g));

        check(cuDevicePrimaryCtxRetain(
            &contexts[g], devices[g]));

        check(cuCtxSetCurrent(contexts[g]));

        check(cuModuleLoad(
            &modules[g], "stencil.ptx"));

        check(cuModuleGetFunction(
            &kernels[g],
            modules[g],
            BUFFERED ? "stencil_buffered"
                     : "stencil_direct"));

#if BUFFERED
        check(cuMemAlloc(&buffers[g], count * sizeof(float)));
#endif

#if HALO
        // Layout: [left halo | count elements | right halo].
        check(cuMemAlloc(&cur[g], (count + 2) * sizeof(float)));
        check(cuMemAlloc(&nxt[g], (count + 2) * sizeof(float)));
#endif
    }

    check(cuCtxSetCurrent(contexts[0]));

    CUdeviceptr xs, ys;

    check(cuMemAllocManaged(
        &xs, n * sizeof(float), CU_MEM_ATTACH_GLOBAL));

    check(cuMemAllocManaged(
        &ys, n * sizeof(float), CU_MEM_ATTACH_GLOBAL));

    // Initialize input on the CPU.
    float *input = reinterpret_cast<float *>(xs);

    for (int i = 0; i < n; i++)
        input[i] = 3.0f * i;

#if PREFETCH
    for (int g = 0; g < num_gpus; g++)
    {
        check(cuCtxSetCurrent(contexts[g]));

        size_t offset = size_t(g) * count * sizeof(float);
        size_t bytes = size_t(count) * sizeof(float);

        check(cuMemPrefetchAsync(xs + offset, bytes, devices[g], nullptr));
        check(cuMemPrefetchAsync(ys + offset, bytes, devices[g], nullptr));
    }

    for (int g = 0; g < num_gpus; g++)
    {
        check(cuCtxSetCurrent(contexts[g]));
        check(cuCtxSynchronize());
    }
#endif

#if HALO
    for (int g = 0; g < num_gpus; g++)
    {
        check(cuCtxSetCurrent(contexts[g]));
        check(cuMemcpy(cur[g] + sizeof(float),
                       xs + size_t(g) * count * sizeof(float),
                       count * sizeof(float)));
    }
#endif

    auto start = std::chrono::steady_clock::now();
    // Stencil iterations.
    for (int j = 0; j < k; j++)
    {
#if HALO
        // Exchange all halos before launching any kernel, so no copy is
        // queued behind a neighbour's running kernel.
        for (int g = 0; g < num_gpus; g++)
        {
            check(cuCtxSetCurrent(contexts[g]));

            int left = (g + num_gpus - 1) % num_gpus;
            int right = (g + 1) % num_gpus;

            // Halos are left neighbour's last and right neighbour's first element.
            check(cuMemcpyPeerAsync(
                cur[g], contexts[g],
                cur[left] + count * sizeof(float), contexts[left],
                sizeof(float), nullptr));
            check(cuMemcpyPeerAsync(
                cur[g] + (count + 1) * sizeof(float), contexts[g],
                cur[right] + sizeof(float), contexts[right],
                sizeof(float), nullptr));
        }
#endif

        for (int g = 0; g < num_gpus; g++)
        {
            check(cuCtxSetCurrent(contexts[g]));

            int offset = g * count;

#if HALO
            int local_n = count + 2, one = 1;
            void *args[] = {
                &cur[g], &nxt[g], &local_n, &one, &count};
#elif BUFFERED
            // Copy the current slice into local memory.
            check(cuMemcpyAsync(
                buffers[g],
                xs + offset * sizeof(float),
                count * sizeof(float),
                nullptr));

            void *args[] = {
                &xs, &buffers[g], &ys,
                &n, &offset, &count};
#else
            void *args[] = {
                &xs, &ys, &n, &offset, &count};
#endif

            check(cuLaunchKernel(
                kernels[g],
                blocks, 1, 1,
                threads, 1, 1,
                0, nullptr,
                args, nullptr));
        }

        // Wait for all GPUs.
        for (int g = 0; g < num_gpus; g++)
        {
            check(cuCtxSetCurrent(contexts[g]));
            check(cuCtxSynchronize());
        }

#if HALO
        std::swap(cur, nxt);
#else
        std::swap(xs, ys);
#endif
    }

    auto end = std::chrono::steady_clock::now();

#if HALO
    for (int g = 0; g < num_gpus; g++)
    {
        check(cuCtxSetCurrent(contexts[g]));
        check(cuMemcpy(xs + size_t(g) * count * sizeof(float),
                       cur[g] + sizeof(float),
                       count * sizeof(float)));
    }
#endif

    double ms = std::chrono::duration<double, std::milli>(
                    end - start)
                    .count();

    std::cout << "Execution time: " << ms << " ms\n";

    // Print result.
    float *result = reinterpret_cast<float *>(xs);

    for (int i = 0; i < std::min(n, 16); i++)
        std::cout << result[i] << " ";

    std::cout << "\n";

    // Free Unified Memory.
    check(cuCtxSetCurrent(contexts[0]));
    check(cuMemFree(xs));
    check(cuMemFree(ys));

    // Cleanup.
    for (int g = 0; g < num_gpus; g++)
    {
        check(cuCtxSetCurrent(contexts[g]));

#if BUFFERED
        check(cuMemFree(buffers[g]));
#endif

#if HALO
        check(cuMemFree(cur[g]));
        check(cuMemFree(nxt[g]));
#endif

        check(cuModuleUnload(modules[g]));
        check(cuCtxSetCurrent(nullptr));
        check(cuDevicePrimaryCtxRelease(devices[g]));
    }
}