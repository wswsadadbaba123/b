#ifndef VECTORDB_VECTOR_STORE_H
#define VECTORDB_VECTOR_STORE_H

#include "types.h"
#include <unordered_map>
#include <mutex>
#include <shared_mutex>

namespace vectordb {

class VectorStore {
public:
    VectorStore() : next_id_(0), dim_(0) {}
    
    explicit VectorStore(size_t dim) : next_id_(0), dim_(dim) {}
    
    idx_t insert(const Vector& vec) {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        if (dim_ == 0) {
            dim_ = vec.size();
        }
        idx_t id = next_id_++;
        vectors_[id] = vec;
        return id;
    }
    
    IDList insert_batch(const Vectors& vecs) {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        IDList ids;
        ids.reserve(vecs.size());
        
        for (const auto& vec : vecs) {
            if (dim_ == 0) {
                dim_ = vec.size();
            }
            idx_t id = next_id_++;
            vectors_[id] = vec;
            ids.push_back(id);
        }
        return ids;
    }
    
    bool insert_with_id(idx_t id, const Vector& vec) {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        if (vectors_.count(id) > 0) {
            return false;
        }
        if (dim_ == 0) {
            dim_ = vec.size();
        }
        vectors_[id] = vec;
        if (id >= next_id_) {
            next_id_ = id + 1;
        }
        return true;
    }
    
    bool get_vector(idx_t id, Vector& out_vec) const {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        auto it = vectors_.find(id);
        if (it == vectors_.end()) {
            return false;
        }
        out_vec = it->second;
        return true;
    }
    
    const float_t* get_vector_ptr(idx_t id) const {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        auto it = vectors_.find(id);
        if (it == vectors_.end()) {
            return nullptr;
        }
        return it->second.data();
    }
    
    bool remove(idx_t id) {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        auto it = vectors_.find(id);
        if (it == vectors_.end()) {
            return false;
        }
        vectors_.erase(it);
        return true;
    }
    
    size_t size() const {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        return vectors_.size();
    }
    
    size_t dim() const {
        return dim_;
    }
    
    bool empty() const {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        return vectors_.empty();
    }
    
    void clear() {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        vectors_.clear();
        next_id_ = 0;
    }
    
    IDList get_all_ids() const {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        IDList ids;
        ids.reserve(vectors_.size());
        for (const auto& pair : vectors_) {
            ids.push_back(pair.first);
        }
        return ids;
    }
    
    bool contains(idx_t id) const {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        return vectors_.count(id) > 0;
    }
    
    void lock_read() const {
        mutex_.lock_shared();
    }
    
    void unlock_read() const {
        mutex_.unlock_shared();
    }

private:
    std::unordered_map<idx_t, Vector> vectors_;
    idx_t next_id_;
    size_t dim_;
    mutable std::shared_mutex mutex_;
};

} // namespace vectordb

#endif // VECTORDB_VECTOR_STORE_H
