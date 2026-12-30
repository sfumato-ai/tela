#pragma once

#ifndef SEPPIA_L2_HINTS
#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
#define SEPPIA_L2_HINTS 1
#else
#define SEPPIA_L2_HINTS 0
#endif
#endif
