/* Windows (MinGW) host builds only: what glibc and newlib give uam and MinGW does not. */
#pragma once
#include <string.h>
static inline char* strchrnul(const char* s, int c) {
    while (*s && *s != (char)c) ++s;
    return (char*)s;
}
