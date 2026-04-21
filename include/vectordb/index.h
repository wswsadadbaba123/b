#ifndef VECTORDB_INDEX_H
#define VECTORDB_INDEX_H

#include "types.h"
#include "vector_store.h"
#include <string>

namespace vectordb {

enum class IndexType {
    BRUTE_FORCE,
    HNSW
};

class Index {
public:
    explicit Index(VectorStore& store) : store_(store) {}
    virtual ~Index() = default;
    
    virtual IndexType type() const = 0;
    virtual std::string name() const = 0;
    
    virtual void build() = 0;
    virtual void add(idx_t id) = 0;
    virtual void remove(idx_t id) = 0;
    
    virtual SearchResults search(const Vector& query, size_t k) const = 0;
    virtual SearchResults search(const float_t* query, size_t k) const = 0;
    
    virtual size_t size() const = 0;
    virtual size_t dim() const = 0;
    
    virtual bool save(const std::string& filepath) const = 0;
    virtual bool load(const std::string& filepath) = 0;
    
    virtual void clear() = 0;

protected:
    VectorStore& store_;
};

} // namespace vectordb

#endif // VECTORDB_INDEX_H
