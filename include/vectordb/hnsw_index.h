#ifndef VECTORDB_HNSW_INDEX_H
#define VECTORDB_HNSW_INDEX_H

#include "index.h"
#include "distance.h"
#include <vector>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <random>
#include <mutex>
#include <shared_mutex>
#include <fstream>
#include <algorithm>

namespace vectordb {

struct HNSWConfig {
    size_t M = 16;
    size_t ef_construction = 200;
    size_t ef_search = 10;
    size_t M_max = 16;
    size_t M_max0 = 32;
    double ml = 1.0 / std::log(16.0);
    
    HNSWConfig() = default;
};

struct HNSWNode {
    idx_t id;
    std::vector<std::vector<idx_t>> neighbors;
    
    HNSWNode() : id(0) {}
    explicit HNSWNode(idx_t i) : id(i) {}
};

class HNSWIndex : public Index {
public:
    explicit HNSWIndex(VectorStore& store) 
        : Index(store), entry_point_(0), max_level_(-1), built_(false) {}
    
    HNSWIndex(VectorStore& store, const HNSWConfig& config)
        : Index(store), config_(config), entry_point_(0), max_level_(-1), built_(false) {}
    
    IndexType type() const override {
        return IndexType::HNSW;
    }
    
    std::string name() const override {
        return "HNSWIndex";
    }
    
    void set_config(const HNSWConfig& config) {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        config_ = config;
    }
    
    void build() override {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        if (built_) return;
        
        IDList all_ids = store_.get_all_ids();
        for (idx_t id : all_ids) {
            add_internal(id);
        }
        built_ = true;
    }
    
    void add(idx_t id) override {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        add_internal(id);
        if (!built_) {
            built_ = true;
        }
    }
    
    void remove(idx_t id) override {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        auto it = nodes_.find(id);
        if (it == nodes_.end()) return;
        
        int node_level = static_cast<int>(it->second.neighbors.size()) - 1;
        
        for (int level = 0; level <= node_level; ++level) {
            for (idx_t neighbor_id : it->second.neighbors[level]) {
                auto neighbor_it = nodes_.find(neighbor_id);
                if (neighbor_it == nodes_.end()) continue;
                
                auto& neighbors = neighbor_it->second.neighbors[level];
                auto remove_it = std::remove(neighbors.begin(), neighbors.end(), id);
                neighbors.erase(remove_it, neighbors.end());
            }
        }
        
        nodes_.erase(it);
        
        if (max_level_ == node_level && nodes_.size() > 0) {
            int new_max = -1;
            for (const auto& pair : nodes_) {
                int node_lvl = static_cast<int>(pair.second.neighbors.size()) - 1;
                if (node_lvl > new_max) {
                    new_max = node_lvl;
                    entry_point_ = pair.first;
                }
            }
            max_level_ = new_max;
        }
        
        if (nodes_.empty()) {
            max_level_ = -1;
            entry_point_ = 0;
        }
    }
    
    SearchResults search(const Vector& query, size_t k) const override {
        return search(query.data(), k);
    }
    
    SearchResults search(const float_t* query, size_t k) const override {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        
        if (nodes_.empty() || k == 0) {
            return SearchResults();
        }
        
        size_t dim = store_.dim();
        if (dim == 0) return SearchResults();
        
        idx_t curr_ep = entry_point_;
        float_t curr_dist = get_distance(query, curr_ep, dim);
        
        for (int level = max_level_; level > 0; --level) {
            bool changed;
            do {
                changed = false;
                auto node_it = nodes_.find(curr_ep);
                if (node_it == nodes_.end()) break;
                
                if (level >= static_cast<int>(node_it->second.neighbors.size())) break;
                
                for (idx_t neighbor_id : node_it->second.neighbors[level]) {
                    float_t dist = get_distance(query, neighbor_id, dim);
                    if (dist < curr_dist) {
                        curr_dist = dist;
                        curr_ep = neighbor_id;
                        changed = true;
                    }
                }
            } while (changed);
        }
        
        size_t ef = std::max(config_.ef_search, k);
        std::priority_queue<SearchResult> candidates;
        std::unordered_set<idx_t> visited;
        
        candidates.emplace(curr_ep, curr_dist);
        visited.insert(curr_ep);
        
        for (int level = 0; level <= std::min(0, max_level_); ++level) {
            std::priority_queue<SearchResult> temp_candidates = candidates;
            std::unordered_set<idx_t> temp_visited = visited;
            
            while (!temp_candidates.empty()) {
                auto top = temp_candidates.top();
                temp_candidates.pop();
                
                auto node_it = nodes_.find(top.id);
                if (node_it == nodes_.end()) continue;
                
                if (level >= static_cast<int>(node_it->second.neighbors.size())) continue;
                
                for (idx_t neighbor_id : node_it->second.neighbors[level]) {
                    if (temp_visited.count(neighbor_id)) continue;
                    temp_visited.insert(neighbor_id);
                    
                    float_t dist = get_distance(query, neighbor_id, dim);
                    
                    if (candidates.size() < ef || dist < candidates.top().distance) {
                        candidates.emplace(neighbor_id, dist);
                        temp_candidates.emplace(neighbor_id, dist);
                        
                        if (candidates.size() > ef) {
                            candidates.pop();
                        }
                    }
                }
            }
        }
        
        SearchResults results;
        results.reserve(std::min(k, candidates.size()));
        
        while (!candidates.empty() && results.size() < k) {
            results.push_back(candidates.top());
            candidates.pop();
        }
        
        std::reverse(results.begin(), results.end());
        return results;
    }
    
    size_t size() const override {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        return nodes_.size();
    }
    
    size_t dim() const override {
        return store_.dim();
    }
    
    bool save(const std::string& filepath) const override {
        std::ofstream ofs(filepath, std::ios::binary);
        if (!ofs) return false;
        
        std::shared_lock<std::shared_mutex> lock(mutex_);
        
        IndexType type = IndexType::HNSW;
        ofs.write(reinterpret_cast<const char*>(&type), sizeof(type));
        
        ofs.write(reinterpret_cast<const char*>(&config_.M), sizeof(config_.M));
        ofs.write(reinterpret_cast<const char*>(&config_.ef_construction), sizeof(config_.ef_construction));
        ofs.write(reinterpret_cast<const char*>(&config_.ef_search), sizeof(config_.ef_search));
        ofs.write(reinterpret_cast<const char*>(&config_.M_max), sizeof(config_.M_max));
        ofs.write(reinterpret_cast<const char*>(&config_.M_max0), sizeof(config_.M_max0));
        ofs.write(reinterpret_cast<const char*>(&config_.ml), sizeof(config_.ml));
        
        ofs.write(reinterpret_cast<const char*>(&entry_point_), sizeof(entry_point_));
        ofs.write(reinterpret_cast<const char*>(&max_level_), sizeof(max_level_));
        
        size_t num_nodes = nodes_.size();
        ofs.write(reinterpret_cast<const char*>(&num_nodes), sizeof(num_nodes));
        
        for (const auto& pair : nodes_) {
            const HNSWNode& node = pair.second;
            ofs.write(reinterpret_cast<const char*>(&node.id), sizeof(node.id));
            
            size_t num_levels = node.neighbors.size();
            ofs.write(reinterpret_cast<const char*>(&num_levels), sizeof(num_levels));
            
            for (size_t level = 0; level < num_levels; ++level) {
                size_t num_neighbors = node.neighbors[level].size();
                ofs.write(reinterpret_cast<const char*>(&num_neighbors), sizeof(num_neighbors));
                
                for (idx_t neighbor_id : node.neighbors[level]) {
                    ofs.write(reinterpret_cast<const char*>(&neighbor_id), sizeof(neighbor_id));
                }
            }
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
        if (type != IndexType::HNSW) {
            ifs.close();
            return false;
        }
        
        ifs.read(reinterpret_cast<char*>(&config_.M), sizeof(config_.M));
        ifs.read(reinterpret_cast<char*>(&config_.ef_construction), sizeof(config_.ef_construction));
        ifs.read(reinterpret_cast<char*>(&config_.ef_search), sizeof(config_.ef_search));
        ifs.read(reinterpret_cast<char*>(&config_.M_max), sizeof(config_.M_max));
        ifs.read(reinterpret_cast<char*>(&config_.M_max0), sizeof(config_.M_max0));
        ifs.read(reinterpret_cast<char*>(&config_.ml), sizeof(config_.ml));
        
        ifs.read(reinterpret_cast<char*>(&entry_point_), sizeof(entry_point_));
        ifs.read(reinterpret_cast<char*>(&max_level_), sizeof(max_level_));
        
        size_t num_nodes;
        ifs.read(reinterpret_cast<char*>(&num_nodes), sizeof(num_nodes));
        
        nodes_.clear();
        nodes_.reserve(num_nodes);
        
        for (size_t i = 0; i < num_nodes; ++i) {
            idx_t node_id;
            ifs.read(reinterpret_cast<char*>(&node_id), sizeof(node_id));
            
            HNSWNode node(node_id);
            
            size_t num_levels;
            ifs.read(reinterpret_cast<char*>(&num_levels), sizeof(num_levels));
            
            node.neighbors.resize(num_levels);
            
            for (size_t level = 0; level < num_levels; ++level) {
                size_t num_neighbors;
                ifs.read(reinterpret_cast<char*>(&num_neighbors), sizeof(num_neighbors));
                
                node.neighbors[level].resize(num_neighbors);
                for (size_t j = 0; j < num_neighbors; ++j) {
                    ifs.read(reinterpret_cast<char*>(&node.neighbors[level][j]), sizeof(node.neighbors[level][j]));
                }
            }
            
            nodes_[node_id] = std::move(node);
        }
        
        built_ = true;
        ifs.close();
        return true;
    }
    
    void clear() override {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        nodes_.clear();
        entry_point_ = 0;
        max_level_ = -1;
        built_ = false;
    }

private:
    HNSWConfig config_;
    std::unordered_map<idx_t, HNSWNode> nodes_;
    idx_t entry_point_;
    int max_level_;
    bool built_;
    mutable std::mt19937 rng_{std::random_device{}()};
    mutable std::shared_mutex mutex_;
    
    int get_random_level() {
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        double r = -std::log(dist(rng_)) * config_.ml;
        return static_cast<int>(r);
    }
    
    float_t get_distance(const float_t* query, idx_t id, size_t dim) const {
        const float_t* vec_ptr = store_.get_vector_ptr(id);
        if (vec_ptr == nullptr) return std::numeric_limits<float_t>::max();
        return Distance::l2_distance_squared(query, vec_ptr, dim);
    }
    
    void add_internal(idx_t id) {
        if (nodes_.count(id)) return;
        
        int new_level = get_random_level();
        HNSWNode new_node(id);
        new_node.neighbors.resize(new_level + 1);
        
        if (nodes_.empty()) {
            nodes_[id] = std::move(new_node);
            entry_point_ = id;
            max_level_ = new_level;
            return;
        }
        
        idx_t curr_ep = entry_point_;
        size_t dim = store_.dim();
        Vector query_vec;
        store_.get_vector(id, query_vec);
        
        for (int level = max_level_; level > new_level; --level) {
            bool changed;
            do {
                changed = false;
                auto node_it = nodes_.find(curr_ep);
                if (node_it == nodes_.end()) break;
                
                if (level >= static_cast<int>(node_it->second.neighbors.size())) break;
                
                for (idx_t neighbor_id : node_it->second.neighbors[level]) {
                    float_t dist_to_neighbor = get_distance(query_vec.data(), neighbor_id, dim);
                    float_t dist_to_curr = get_distance(query_vec.data(), curr_ep, dim);
                    
                    if (dist_to_neighbor < dist_to_curr) {
                        curr_ep = neighbor_id;
                        changed = true;
                    }
                }
            } while (changed);
        }
        
        for (int level = std::min(new_level, max_level_); level >= 0; --level) {
            size_t ef = config_.ef_construction;
            
            std::priority_queue<SearchResult> candidates;
            std::unordered_set<idx_t> visited;
            
            float_t init_dist = get_distance(query_vec.data(), curr_ep, dim);
            candidates.emplace(curr_ep, init_dist);
            visited.insert(curr_ep);
            
            std::priority_queue<SearchResult> temp_candidates = candidates;
            while (!temp_candidates.empty()) {
                auto top = temp_candidates.top();
                temp_candidates.pop();
                
                auto node_it = nodes_.find(top.id);
                if (node_it == nodes_.end()) continue;
                
                if (level >= static_cast<int>(node_it->second.neighbors.size())) continue;
                
                for (idx_t neighbor_id : node_it->second.neighbors[level]) {
                    if (visited.count(neighbor_id)) continue;
                    visited.insert(neighbor_id);
                    
                    float_t dist = get_distance(query_vec.data(), neighbor_id, dim);
                    
                    if (candidates.size() < ef || dist < candidates.top().distance) {
                        candidates.emplace(neighbor_id, dist);
                        temp_candidates.emplace(neighbor_id, dist);
                        
                        if (candidates.size() > ef) {
                            candidates.pop();
                        }
                    }
                }
            }
            
            size_t M = (level == 0) ? config_.M_max0 : config_.M_max;
            std::vector<idx_t> selected_neighbors;
            
            while (!candidates.empty() && selected_neighbors.size() < M) {
                selected_neighbors.push_back(candidates.top().id);
                candidates.pop();
            }
            
            new_node.neighbors[level] = selected_neighbors;
            
            for (idx_t neighbor_id : selected_neighbors) {
                auto neighbor_it = nodes_.find(neighbor_id);
                if (neighbor_it == nodes_.end()) continue;
                
                auto& neighbor_neighbors = neighbor_it->second.neighbors[level];
                neighbor_neighbors.push_back(id);
                
                size_t max_conn = (level == 0) ? config_.M_max0 : config_.M_max;
                if (neighbor_neighbors.size() > max_conn) {
                    std::vector<std::pair<float_t, idx_t>> distances;
                    for (idx_t nid : neighbor_neighbors) {
                        float_t d = get_distance(store_.get_vector_ptr(neighbor_id), nid, dim);
                        distances.emplace_back(d, nid);
                    }
                    std::sort(distances.begin(), distances.end());
                    neighbor_neighbors.clear();
                    for (size_t i = 0; i < max_conn && i < distances.size(); ++i) {
                        neighbor_neighbors.push_back(distances[i].second);
                    }
                }
            }
            
            if (!selected_neighbors.empty()) {
                float_t min_dist = std::numeric_limits<float_t>::max();
                idx_t best_id = selected_neighbors[0];
                for (idx_t nid : selected_neighbors) {
                    float_t d = get_distance(query_vec.data(), nid, dim);
                    if (d < min_dist) {
                        min_dist = d;
                        best_id = nid;
                    }
                }
                curr_ep = best_id;
            }
        }
        
        nodes_[id] = std::move(new_node);
        
        if (new_level > max_level_) {
            max_level_ = new_level;
            entry_point_ = id;
        }
    }
};

} // namespace vectordb

#endif // VECTORDB_HNSW_INDEX_H
