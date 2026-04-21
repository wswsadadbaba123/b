#include <vectordb/vectordb.h>
#include <cassert>
#include <iostream>
#include <cmath>
#include <fstream>
#include <random>

int main() {
    std::cout << "=== Testing HNSWIndex ===" << std::endl;
    
    std::cout << "Test 1: Basic index operations" << std::endl;
    
    vectordb::VectorStore store;
    vectordb::HNSWConfig config;
    config.M = 8;
    config.ef_construction = 50;
    config.ef_search = 10;
    
    vectordb::HNSWIndex index(store, config);
    
    assert(index.type() == vectordb::IndexType::HNSW);
    assert(index.name() == "HNSWIndex");
    assert(index.size() == 0);
    assert(index.empty());
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 2: Insert and search simple case" << std::endl;
    
    vectordb::Vector v1 = {0.0f, 0.0f};
    vectordb::Vector v2 = {1.0f, 0.0f};
    vectordb::Vector v3 = {0.0f, 1.0f};
    vectordb::Vector v4 = {1.0f, 1.0f};
    vectordb::Vector v5 = {2.0f, 2.0f};
    
    vectordb::idx_t id1 = store.insert(v1);
    vectordb::idx_t id2 = store.insert(v2);
    vectordb::idx_t id3 = store.insert(v3);
    vectordb::idx_t id4 = store.insert(v4);
    vectordb::idx_t id5 = store.insert(v5);
    
    index.build();
    assert(index.size() == 5);
    assert(!index.empty());
    assert(index.dim() == 2);
    std::cout << "   PASSED (index built with " << index.size() << " vectors)" << std::endl;
    
    std::cout << "Test 3: Search for nearest to origin" << std::endl;
    
    vectordb::Vector query = {0.0f, 0.0f};
    vectordb::SearchResults results = index.search(query, 1);
    
    assert(results.size() == 1);
    assert(results[0].id == id1);
    assert(std::abs(results[0].distance - 0.0f) < 1e-6);
    std::cout << "   PASSED (nearest: id=" << results[0].id << ", dist=" << results[0].distance << ")" << std::endl;
    
    std::cout << "Test 4: Search for nearest to (2, 2)" << std::endl;
    
    vectordb::Vector query_far = {2.0f, 2.0f};
    vectordb::SearchResults far_results = index.search(query_far, 1);
    
    assert(far_results.size() == 1);
    assert(far_results[0].id == id5);
    assert(std::abs(far_results[0].distance - 0.0f) < 1e-6);
    std::cout << "   PASSED (nearest: id=" << far_results[0].id << ", dist=" << far_results[0].distance << ")" << std::endl;
    
    std::cout << "Test 5: Add single vector after build" << std::endl;
    
    vectordb::Vector v6 = {3.0f, 3.0f};
    vectordb::idx_t id6 = store.insert(v6);
    index.add(id6);
    
    assert(index.size() == 6);
    
    vectordb::Vector query_v6 = {3.0f, 3.0f};
    vectordb::SearchResults v6_results = index.search(query_v6, 1);
    assert(v6_results.size() == 1);
    assert(v6_results[0].id == id6);
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 6: Remove vector" << std::endl;
    
    index.remove(id6);
    assert(index.size() == 5);
    
    vectordb::SearchResults after_remove = index.search(query_v6, 1);
    assert(after_remove.size() == 1);
    assert(after_remove[0].id != id6);
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 7: Random vectors test" << std::endl;
    
    const size_t num_random = 100;
    const size_t dim = 16;
    
    vectordb::VectorStore random_store;
    vectordb::HNSWIndex random_index(random_store);
    
    std::random_device rd;
    std::mt19937 rng(rd());
    std::uniform_real_distribution<float_t> dist(-1.0f, 1.0f);
    
    for (size_t i = 0; i < num_random; ++i) {
        vectordb::Vector vec(dim);
        for (size_t j = 0; j < dim; ++j) {
            vec[j] = dist(rng);
        }
        random_store.insert(vec);
    }
    
    random_index.build();
    assert(random_index.size() == num_random);
    std::cout << "   Built index with " << num_random << " random vectors" << std::endl;
    
    vectordb::Vector query_random(dim);
    for (size_t j = 0; j < dim; ++j) {
        query_random[j] = dist(rng);
    }
    
    vectordb::SearchResults random_results = random_index.search(query_random, 5);
    assert(random_results.size() == 5);
    std::cout << "   Search returned " << random_results.size() << " results" << std::endl;
    
    bool sorted = true;
    for (size_t i = 1; i < random_results.size(); ++i) {
        if (random_results[i].distance < random_results[i-1].distance) {
            sorted = false;
            break;
        }
    }
    assert(sorted);
    std::cout << "   Results are sorted by distance" << std::endl;
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 8: Clear index" << std::endl;
    
    random_index.clear();
    assert(random_index.size() == 0);
    assert(random_index.empty());
    
    vectordb::SearchResults after_clear = random_index.search(query_random, 5);
    assert(after_clear.empty());
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 9: Persistence - save and load" << std::endl;
    
    const std::string test_file = "test_hnsw.index";
    
    bool saved = index.save(test_file);
    assert(saved);
    std::cout << "   Saved successfully" << std::endl;
    
    vectordb::VectorStore load_store;
    vectordb::HNSWIndex load_index(load_store);
    
    for (size_t i = 0; i < 5; ++i) {
        vectordb::Vector vec(2);
        load_store.insert(vec);
    }
    
    bool loaded = load_index.load(test_file);
    assert(loaded);
    assert(load_index.size() == 5);
    std::cout << "   Loaded successfully" << std::endl;
    
    vectordb::SearchResults loaded_results = load_index.search(query, 1);
    assert(loaded_results.size() == 1);
    assert(loaded_results[0].distance < 1e-6);
    std::cout << "   Verification passed" << std::endl;
    
    std::remove(test_file.c_str());
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 10: Search with larger k than available" << std::endl;
    
    vectordb::SearchResults too_many = index.search(query, 100);
    assert(too_many.size() <= index.size());
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 11: Search with k=0" << std::endl;
    
    vectordb::SearchResults zero_k = index.search(query, 0);
    assert(zero_k.empty());
    std::cout << "   PASSED" << std::endl;
    
    std::cout << std::endl;
    std::cout << "=== All HNSWIndex tests PASSED ===" << std::endl;
    
    return 0;
}
