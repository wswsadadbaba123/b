#ifndef VECTORDB_TYPES_H
#define VECTORDB_TYPES_H

#include <cstdint>
#include <vector>
#include <tuple>

namespace vectordb {

using idx_t = uint64_t;
using float_t = float;

struct SearchResult {
    idx_t id;
    float_t distance;
    
    SearchResult() : id(0), distance(0.0f) {}
    SearchResult(idx_t i, float_t d) : id(i), distance(d) {}
    
    bool operator<(const SearchResult& other) const {
        return distance < other.distance;
    }
};

using Vector = std::vector<float_t>;
using Vectors = std::vector<Vector>;
using IDList = std::vector<idx_t>;
using SearchResults = std::vector<SearchResult>;

} // namespace vectordb

#endif // VECTORDB_TYPES_H
