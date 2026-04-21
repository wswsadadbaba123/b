#ifndef VECTORDB_BRUTE_FORCE_INDEX_H
#define VECTORDB_BRUTE_FORCE_INDEX_H

#include "index.h"
#include "distance.h"
#include <algorithm>
#include <queue>
#include <mutex>
#include <shared_mutex>
#include <fstream>

namespace vectordb {

class BruteForceIndex : public Index {
public:
    explicit BruteForceIndex(VectorStore& store) 
        : Index(store), built_(false) {}
    
    IndexType type() const override {
        return IndexType::BRUTE_FORCE;
    }
    
    std::string name() const override {
        return "BruteForceIndex";
    }
    
    void build() override {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        if (!built_) {
            IDList all_ids = store_.get_all_ids();
            ids_ = std::move(all_ids);
            built_ = true;
        }
    }
    
    void add(idx_t id) override {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        if (!built_) {
            build();
        }
        if (std::find(ids_.begin(), ids_.end(), id) == ids_.end()) {
            ids_.push_back(id);
        }
    }
    
    void remove(idx_t id) override {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        auto it = std::find(ids_.begin(), ids_.end(), id);
        if (it != ids_.end()) {
            ids_.erase(it);
        }
    }
    
    SearchResults search(const Vector& query, size_t k) const override {
        return search(query.data(), k);
    }
    
    SearchResults search(const float_t* query, size_t k) const override {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        
        if (k == 0 || ids_.empty()) {
            return SearchResults();
        }
        
        size_t dim = store_.dim();
        if (dim == 0) {
            return SearchResults();
        }
        
        auto cmp = [](const SearchResult& a, const SearchResult& b) {
            return a.distance < b.distance;
        };
        
        std::priority_queue<SearchResult, std::vector<SearchResult>, decltype(cmp)> pq(cmp);
        
        store_.lock_read();
        for (idx_t id : ids_) {
            const float_t* vec_ptr = store_.get_vector_ptr(id);
            if (vec_ptr == nullptr) continue;
            
            float_t dist = Distance::l2_distance_squared(query, vec_ptr, dim);
            
            if (pq.size() < k) {
                pq.emplace(id, std::sqrt(dist));
            } else if (dist < pq.top().distance * pq.top().distance) {
                pq.pop();
                pq.emplace(id, std::sqrt(dist));
            }
        }
        store_.unlock_read();
        
        SearchResults results;
        results.reserve(pq.size());
        while (!pq.empty()) {
            results.push_back(pq.top());
            pq.pop();
        }
        std::reverse(results.begin(), results.end());
        
        return results;
    }
    
    size_t size() const override {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        return ids_.size();
    }
    
    size_t dim() const override {
        return store_.dim();
    }
    
    bool save(const std::string& filepath) const override {
        std::ofstream ofs(filepath, std::ios::binary);
        if (!ofs) return false;
        
        std::shared_lock<std::shared_mutex> lock(mutex_);
        
        IndexType type = IndexType::BRUTE_FORCE;
        ofs.write(reinterpret_cast<const char*>(&type), sizeof(type));
        
        size_t num_ids = ids_.size();
        ofs.write(reinterpret_cast<const char*>(&num_ids), sizeof(num_ids));
        
        for (idx_t id : ids_) {
            ofs.write(reinterpret_cast<const char*>(&id), sizeof(id));
        }
        
        ofs.close();
        return true;
    }
    
    bool load(const std::string& filepath) override {
        std::ifstream ifs(filepath, std::ios::binary);
        if (!ifs) return false;
        
        std::unique_lock<std::shared_mutex> lock(mutex_);
        
        IndexType type;
        ifs.read(reinterpret_cast<char*>(&type), sizeof(type));
        if (type != IndexType::BRUTE_FORCE) {
            ifs.close();
            return false;
        }
        
        size_t num_ids;
        ifs.read(reinterpret_cast<char*>(&num_ids), sizeof(num_ids));
        
        ids_.clear();
        ids_.reserve(num_ids);
        
        for (size_t i = 0; i < num_ids; ++i) {
            idx_t id;
            ifs.read(reinterpret_cast<char*>(&id), sizeof(id));
            ids_.push_back(id);
        }
        
        built_ = true;
        ifs.close();
        return true;
    }
    
    void clear() override {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        ids_.clear();
        built_ = false;
    }

private:
    IDList ids_;
    bool built_;
    mutable std::shared_mutex mutex_;
};

} // namespace vectordb

#endif // VECTORDB_BRUTE_FORCE_INDEX_H
