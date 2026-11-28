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