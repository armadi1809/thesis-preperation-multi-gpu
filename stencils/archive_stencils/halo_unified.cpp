// Reference only (not benchmarked): like the halo variant, but the per-GPU
// segments (slice + one halo cell per side) live in one Unified Memory
// allocation, padded to 2 MiB so no page is shared between GPUs. Halos are
// exchanged with 4-byte cuMemcpyAsync calls on the managed memory.
#include <cuda.h>
#include <iostream>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <string>
#include <vector>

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
    int w = 1; // halo width per side
    int local_n = count + 2 * w;

    std::vector<CUdevice> devices(num_gpus);
    std::vector<CUcontext> contexts(num_gpus);
    std::vector<CUmodule> modules(num_gpus);
    std::vector<CUfunction> kernels(num_gpus);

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
            &kernels[g], modules[g], "stencil_direct"));

    }

    check(cuCtxSetCurrent(contexts[0]));

    size_t page = 2 << 20;
    size_t seg = (local_n * sizeof(float) + page - 1) / page * page;

    CUdeviceptr cur_base, nxt_base;
    check(cuMemAllocManaged(&cur_base, num_gpus * seg, CU_MEM_ATTACH_GLOBAL));
    check(cuMemAllocManaged(&nxt_base, num_gpus * seg, CU_MEM_ATTACH_GLOBAL));

    for (int g = 0; g < num_gpus; g++)
    {
        cur[g] = cur_base + g * seg;
        nxt[g] = nxt_base + g * seg;
    }

    CUdeviceptr xs, ys;

    check(cuMemAllocManaged(
        &xs, n * sizeof(float), CU_MEM_ATTACH_GLOBAL));

    check(cuMemAllocManaged(
        &ys, n * sizeof(float), CU_MEM_ATTACH_GLOBAL));

    // Initialize input on the CPU.
    float *input = reinterpret_cast<float *>(xs);

    for (int i = 0; i < n; i++)
        input[i] = 3.0f * i;


    for (int g = 0; g < num_gpus; g++)
    {
        check(cuCtxSetCurrent(contexts[g]));

        size_t left = (size_t(g) * count + n - w) % n;
        size_t mine = size_t(g) * count;
        size_t right = (size_t(g) + 1) * count % n;

        check(cuMemcpy(cur[g], xs + left * sizeof(float),
                       w * sizeof(float)));
        check(cuMemcpy(cur[g] + w * sizeof(float),
                       xs + mine * sizeof(float),
                       count * sizeof(float)));
        check(cuMemcpy(cur[g] + (w + count) * sizeof(float),
                       xs + right * sizeof(float),
                       w * sizeof(float)));
    }

    for (int g = 0; g < num_gpus; g++)
    {
        check(cuCtxSetCurrent(contexts[g]));
        check(cuMemPrefetchAsync(cur[g], seg, devices[g], nullptr));
        check(cuMemPrefetchAsync(nxt[g], seg, devices[g], nullptr));
    }

    for (int g = 0; g < num_gpus; g++)
    {
        check(cuCtxSetCurrent(contexts[g]));
        check(cuCtxSynchronize());
    }

    auto start = std::chrono::steady_clock::now();
    // Stencil iterations.
    for (int j = 0; j < k; j++)
    {
        // Exchange all halos before launching any kernel, so no copy is
        // queued behind a neighbour's running kernel.
        for (int g = 0; g < num_gpus; g++)
        {
            check(cuCtxSetCurrent(contexts[g]));

            int left = (g + num_gpus - 1) % num_gpus;
            int right = (g + 1) % num_gpus;

            // Halos are left neighbour's last and right neighbour's first element.
            check(cuMemcpyAsync(
                cur[g],
                cur[left] + count * sizeof(float),
                sizeof(float), nullptr));
            check(cuMemcpyAsync(
                cur[g] + (count + 1) * sizeof(float),
                cur[right] + sizeof(float),
                sizeof(float), nullptr));
        }

        for (int g = 0; g < num_gpus; g++)
        {
            check(cuCtxSetCurrent(contexts[g]));

            int first = 1, len = count;
            blocks = (len + threads - 1) / threads;
            void *args[] = {
                &cur[g], &nxt[g], &local_n, &first, &len};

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

        std::swap(cur, nxt);
    }

    auto end = std::chrono::steady_clock::now();

    for (int g = 0; g < num_gpus; g++)
    {
        check(cuCtxSetCurrent(contexts[g]));
        check(cuMemcpy(xs + size_t(g) * count * sizeof(float),
                       cur[g] + w * sizeof(float),
                       count * sizeof(float)));
    }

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

    check(cuMemFree(cur_base));
    check(cuMemFree(nxt_base));

    // Cleanup.
    for (int g = 0; g < num_gpus; g++)
    {
        check(cuCtxSetCurrent(contexts[g]));


        check(cuModuleUnload(modules[g]));
        check(cuCtxSetCurrent(nullptr));
        check(cuDevicePrimaryCtxRelease(devices[g]));
    }
}