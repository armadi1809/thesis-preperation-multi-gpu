extern "C" __global__ void stencil_direct(const float *xs, float *ys,
                                          int n, int offset, int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < count)
    {
        int idx = offset + i;

        ys[idx] = (xs[(idx + n - 1) % n] +
                   xs[idx] +
                   xs[(idx + 1) % n]) /
                  3.0f;
    }
}

extern "C" __global__ void stencil_buffered(const float *xs,
                                            const float *buffer,
                                            float *ys,
                                            int n, int offset, int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < count)
    {
        float left = i == 0
                         ? xs[(offset + n - 1) % n]
                         : buffer[i - 1];

        float right = i == count - 1
                          ? xs[(offset + count) % n]
                          : buffer[i + 1];

        ys[offset + i] = (left + buffer[i] + right) / 3.0f;
    }
}