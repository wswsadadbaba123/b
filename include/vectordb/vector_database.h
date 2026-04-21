#ifndef VECTORDB_VECTOR_DATABASE_H
#define VECTORDB_VECTOR_DATABASE_H

#include "types.h"
#include "vector_store.h"
#include "index.h"
#include "brute_force_index.h"
#include "hnsw_index.h"
#include <memory>
#include <string>
#include <mutex>
#include <shared_mutex>
#include <fstream>

namespace vectordb {

struct DatabaseConfig {
    size_t dimension = 0;
    IndexType index_type = IndexType::BRUTE_FORCE;
    HNSWConfig hnsw_config;
};

class VectorDatabase {
public:
    VectorDatabase() : config_{}, index_type_(IndexType::BRUTE_FORCE) {}
    
    explicit VectorDatabase(const DatabaseConfig& config)
        : config_(config), index_type_(config.index_type) {
        store_ = std::make_unique<VectorStore>(config.dimension);
        create_index(config.index_type);
    }
    
    idx_t insert(const Vector& vec) {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        idx_t id = store_->insert(vec);
        if (index_) {
            index_->add(id);
        }
        return id;
    }
    
    IDList insert_batch(const Vectors& vecs) {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        IDList ids = store_->insert_batch(vecs);
        if (index_) {
            for (idx_t id : ids) {
                index_->add(id);
            }
        }
        return ids;
    }
    
    bool insert_with_id(idx_t id, const Vector& vec) {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        bool success = store_->insert_with_id(id, vec);
        if (success && index_) {
            index_->add(id);
        }
        return success;
    }
    
    SearchResults search(const Vector& query, size_t k) {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        if (!index_) {
            return SearchResults();
        }
        return index_->search(query, k);
    }
    
    SearchResults search(const float_t* query, size_t k, size_t dim) {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        if (!index_) {
            return SearchResults();
        }
        Vector query_vec(query, query + dim);
        return index_->search(query_vec, k);
    }
    
    bool remove(idx_t id) {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        if (index_) {
            index_->remove(id);
        }
        return store_->remove(id);
    }
    
    bool get_vector(idx_t id, Vector& out_vec) const {
        return store_->get_vector(id, out_vec);
    }
    
    void build_index() {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        if (index_) {
            index_->build();
        }
    }
    
    void rebuild_index(IndexType type) {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        create_index(type);
        if (index_) {
            index_->build();
        }
        index_type_ = type;
    }
    
    IndexType index_type() const {
        return index_type_;
    }
    
    size_t size() const {
        return store_->size();
    }
    
    size_t dim() const {
        return store_->dim();
    }
    
    bool empty() const {
        return store_->empty();
    }
    
    void clear() {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        if (index_) {
            index_->clear();
        }
        store_->clear();
    }
    
    bool save(const std::string& filepath) const {
        std::ofstream ofs(filepath, std::ios::binary);
        if (!ofs) return false;
        
        std::shared_lock<std::shared_mutex> lock(mutex_);
        
        uint32_t magic = 0x5644425F;
        ofs.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        
        size_t dimension = store_->dim();
        ofs.write(reinterpret_cast<const char*>(&dimension), sizeof(dimension));
        
        ofs.write(reinterpret_cast<const char*>(&index_type_), sizeof(index_type_));
        
        IDList all_ids = store_->get_all_ids();
        size_t num_vectors = all_ids.size();
        ofs.write(reinterpret_cast<const char*>(&num_vectors), sizeof(num_vectors));
        
        for (idx_t id : all_ids) {
            Vector vec;
            store_->get_vector(id, vec);
            
            ofs.write(reinterpret_cast<const char*>(&id), sizeof(id));
            size_t vec_size = vec.size();
            ofs.write(reinterpret_cast<const char*>(&vec_size), sizeof(vec_size));
            ofs.write(reinterpret_cast<const char*>(vec.data()), vec_size * sizeof(float_t));
        }
        
        ofs.close();
        
        std::string index_path = filepath + ".index";
        if (index_) {
            return index_->save(index_path);
        }
        return true;
    }
    
    bool load(const std::string& filepath) {
        std::ifstream ifs(filepath, std::ios::binary);
        if (!ifs) return false;
        
        std::unique_lock<std::shared_mutex> lock(mutex_);
        
        uint32_t magic;
        ifs.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        if (magic != 0x5644425F) {
            ifs.close();
            return false;
        }
        
        size_t dimension;
        ifs.read(reinterpret_cast<char*>(&dimension), sizeof(dimension));
        
        IndexType type;
        ifs.read(reinterpret_cast<char*>(&type), sizeof(type));
        
        size_t num_vectors;
        ifs.read(reinterpret_cast<char*>(&num_vectors), sizeof(num_vectors));
        
        store_ = std::make_unique<VectorStore>(dimension);
        
        for (size_t i = 0; i < num_vectors; ++i) {
            idx_t id;
            ifs.read(reinterpret_cast<char*>(&id), sizeof(id));
            
            size_t vec_size;
            ifs.read(reinterpret_cast<char*>(&vec_size), sizeof(vec_size));
            
            Vector vec(vec_size);
            ifs.read(reinterpret_cast<char*>(vec.data()), vec_size * sizeof(float_t));
            
            store_->insert_with_id(id, vec);
        }
        
        ifs.close();
        
        create_index(type);
        index_type_ = type;
        
        std::string index_path = filepath + ".index";
        if (index_) {
            index_->load(index_path);
        }
        
        return true;
    }
    
    bool save_index(const std::string& filepath) const {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        if (index_) {
            return index_->save(filepath);
        }
        return false;
    }
    
    bool load_index(const std::string& filepath) {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        if (index_) {
            return index_->load(filepath);
        }
        return false;
    }
    
    void set_hnsw_config(const HNSWConfig& config) {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        if (index_type_ == IndexType::HNSW) {
            if (auto* hnsw_idx = dynamic_cast<HNSWIndex*>(index_.get())) {
                hnsw_idx->set_config(config);
            }
        }
        config_.hnsw_config = config;
    }

private:
    std::unique_ptr<VectorStore> store_;
    std::unique_ptr<Index> index_;
    DatabaseConfig config_;
    IndexType index_type_;
    mutable std::shared_mutex mutex_;
    
    void create_index(IndexType type) {
        switch (type) {
            case IndexType::BRUTE_FORCE:
                index_ = std::make_unique<BruteForceIndex>(*store_);
                break;
            case IndexType::HNSW:
                index_ = std::make_unique<HNSWIndex>(*store_, config_.hnsw_config);
                break;
        }
    }
};

} // namespace vectordb

#endif // VECTORDB_VECTOR_DATABASE_H
