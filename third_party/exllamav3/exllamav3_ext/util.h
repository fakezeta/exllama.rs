// Minimal stand-in for upstream exllamav3/exllamav3_ext/util.h (MIT, Turboderp).
// The int8 GEMV device header only uses these three macros; the host-side
// PyTorch/TORCH_CHECK helpers are deliberately omitted.
#pragma once

#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif
#ifndef MAX
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#endif
#ifndef CEIL_DIVIDE
#define CEIL_DIVIDE(x, size) (((x) + (size) - 1) / (size))
#endif
