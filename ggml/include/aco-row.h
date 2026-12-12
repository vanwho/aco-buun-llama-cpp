#ifndef ACO_ROW_H
#define ACO_ROW_H

// Standalone C99 / CUDA row addressing. Neither bank implies a KV format.
// Each address refers to a whole logical row within the caller's layer.
#include <stdint.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ACO_ROW_INLINE static __host__ __device__ __forceinline__
#else
#define ACO_ROW_INLINE static inline
#endif

#define ACO_ROW_MASKED (-1)

// Hot rows are nonnegative. Cold row zero is -2. Addition before negation
// keeps decoding INT32_MIN defined. Only call this for a cold reference.
ACO_ROW_INLINE uint32_t aco_cold_index(int32_t ref) {
    return (uint32_t) (-(ref + 2));
}

ACO_ROW_INLINE int32_t aco_checked_ref(int32_t ref, uint32_t hot_rows, uint32_t cold_rows) {
    if (ref >= 0) {
        return (uint32_t) ref < hot_rows ? ref : ACO_ROW_MASKED;
    }
    return ref < ACO_ROW_MASKED && aco_cold_index(ref) < cold_rows ? ref : ACO_ROW_MASKED;
}

// -1 denotes a missing bank. The caller must distinguish intentionally
// masked positions from a required row that has no valid backing.
ACO_ROW_INLINE int32_t aco_row_ref(int32_t hot, int32_t cold, uint32_t hot_rows, uint32_t cold_rows) {
    if (hot >= 0) {
        return aco_checked_ref(hot, hot_rows, cold_rows);
    }
    if (hot != -1 || cold < 0 || cold == INT32_MAX || (uint32_t) cold >= cold_rows) {
        return ACO_ROW_MASKED;
    }
    return -cold - 2;
}

#undef ACO_ROW_INLINE
#endif
