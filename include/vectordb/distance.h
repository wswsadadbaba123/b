#ifndef VECTORDB_DISTANCE_H
#define VECTORDB_DISTANCE_H

#include "types.h"
#include <cmath>
#include <cstddef>

namespace vectordb {

class Distance {
public:
    static float_t l2_distance(const float_t* a, const float_t* b, size_t dim) {
        float_t dist = 0.0f;
        for (size_t i = 0; i < dim; ++i) {
            float_t diff = a[i] - b[i];
            dist += diff * diff;
        }
        return std::sqrt(dist);
    }
    
    static float_t l2_distance_squared(const float_t* a, const float_t* b, size_t dim) {
        float_t dist = 0.0f;
        for (size_t i = 0; i < dim; ++i) {
            float_t diff = a[i] - b[i];
            dist += diff * diff;
        }
        return dist;
    }
    
    static float_t l2_distance(const Vector& a, const Vector& b) {
        return l2_distance(a.data(), b.data(), std::min(a.size(), b.size()));
    }
    
    static float_t l2_distance_squared(const Vector& a, const Vector& b) {
        return l2_distance_squared(a.data(), b.data(), std::min(a.size(), b.size()));
    }
};

} // namespace vectordb

#endif // VECTORDB_DISTANCE_H
