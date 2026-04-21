#include <vectordb/vectordb.h>
#include <cassert>
#include <iostream>
#include <cmath>
#include <fstream>

int main() {
    std::cout << "=== Testing BruteForceIndex ===" << std::endl;
    
    std::cout << "Test 1: Basic index operations" << std::endl;
    
    vectordb::VectorStore store;
    vectordb::BruteForceIndex index(store);
    
    assert(index.type() == vectordb::IndexType::BRUTE_FORCE);
    assert(index.name() == "BruteForceIndex");
    assert(index.size() == 0);
    assert(index.empty());
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 2: Build index with vectors" << std::endl;
    
    vectordb::Vector v1 = {0.0f, 0.0f};
    vectordb::Vector v2 = {1.0f, 0.0f};
    vectordb::Vector v3 = {0.0f, 1.0f};
    vectordb::Vector v4 = {1.0f, 1.0f};
    
    vectordb::idx_t id1 = store.insert(v1);
    vectordb::idx_t id2 = store.insert(v2);
    vectordb::idx_t id3 = store.insert(v3);
    vectordb::idx_t id4 = store.insert(v4);
    
    index.build();
    assert(index.size() == 4);
    assert(!index.empty());
    assert(index.dim() == 2);
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 3: Search - find nearest to origin" << std::endl;
    
    vectordb::Vector query = {0.0f, 0.0f};
    vectordb::SearchResults results = index.search(query, 2);
    
    assert(results.size() == 2);
    assert(results[0].distance == 0.0f);
    assert(results[0].id == id1);
    
    float_t next_dist = results[1].distance;
    assert(std::abs(next_dist - 1.0f) < 1e-6);
    std::cout << "   PASSED (first: id=" << results[0].id << ", dist=" << results[0].distance << ")" << std::endl;
    
    std::cout << "Test 4: Search - find nearest to center" << std::endl;
    
    vectordb::Vector query_center = {0.5f, 0.5f};
    vectordb::SearchResults center_results = index.search(query_center, 4);
    
    assert(center_results.size() == 4);
    
    float_t expected_dist = std::sqrt(0.5f * 0.5f + 0.5f * 0.5f);
    for (const auto& r : center_results) {
        assert(std::abs(r.distance - expected_dist) < 1e-6);
    }
    std::cout << "   PASSED (all " << center_results.size() << " results have equal distance: " << center_results[0].distance << ")" << std::endl;
    
    std::cout << "Test 5: Add single vector after build" << std::endl;
    
    vectordb::Vector v5 = {2.0f, 2.0f};
    vectordb::idx_t id5 = store.insert(v5);
    index.add(id5);
    
    assert(index.size() == 5);
    
    vectordb::Vector query_far = {2.0f, 2.0f};
    vectordb::SearchResults far_results = index.search(query_far, 1);
    assert(far_results.size() == 1);
    assert(far_results[0].id == id5);
    assert(far_results[0].distance == 0.0f);
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 6: Remove vector" << std::endl;
    
    index.remove(id5);
    assert(index.size() == 4);
    
    vectordb::SearchResults after_remove = index.search(query_far, 1);
    assert(after_remove.size() == 1);
    assert(after_remove[0].id != id5);
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 7: Search with larger k than available" << std::endl;
    
    vectordb::SearchResults too_many = index.search(query, 100);
    assert(too_many.size() == 4);
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 8: Search with k=0" << std::endl;
    
    vectordb::SearchResults zero_k = index.search(query, 0);
    assert(zero_k.empty());
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 9: Raw pointer search" << std::endl;
    
    float_t raw_query[] = {0.0f, 0.0f};
    vectordb::SearchResults raw_results = index.search(raw_query, 1);
    assert(raw_results.size() == 1);
    assert(raw_results[0].id == id1);
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 10: Clear index" << std::endl;
    
    index.clear();
    assert(index.size() == 0);
    assert(index.empty());
    
    vectordb::SearchResults after_clear = index.search(query, 1);
    assert(after_clear.empty());
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 11: Persistence - save and load" << std::endl;
    
    index.build();
    
    const std::string test_file = "test_brute_force.index";
    
    bool saved = index.save(test_file);
    assert(saved);
    std::cout << "   Saved successfully" << std::endl;
    
    index.clear();
    assert(index.size() == 0);
    
    bool loaded = index.load(test_file);
    assert(loaded);
    assert(index.size() == 4);
    std::cout << "   Loaded successfully" << std::endl;
    
    vectordb::SearchResults loaded_results = index.search(query, 2);
    assert(loaded_results.size() == 2);
    assert(loaded_results[0].id == id1);
    std::cout << "   Verification passed" << std::endl;
    
    std::remove(test_file.c_str());
    std::cout << "   PASSED" << std::endl;
    
    std::cout << std::endl;
    std::cout << "=== All BruteForceIndex tests PASSED ===" << std::endl;
    
    return 0;
}
