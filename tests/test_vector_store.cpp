#include <vectordb/vectordb.h>
#include <cassert>
#include <iostream>

int main() {
    std::cout << "=== Testing VectorStore ===" << std::endl;
    
    vectordb::VectorStore store;
    
    std::cout << "Test 1: Empty store" << std::endl;
    assert(store.empty());
    assert(store.size() == 0);
    assert(store.dim() == 0);
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 2: Single vector insertion" << std::endl;
    vectordb::Vector v1 = {1.0f, 2.0f, 3.0f};
    vectordb::idx_t id1 = store.insert(v1);
    assert(store.size() == 1);
    assert(store.dim() == 3);
    assert(store.contains(id1));
    
    vectordb::Vector retrieved;
    assert(store.get_vector(id1, retrieved));
    assert(retrieved.size() == 3);
    assert(retrieved[0] == 1.0f);
    assert(retrieved[1] == 2.0f);
    assert(retrieved[2] == 3.0f);
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 3: Batch insertion" << std::endl;
    vectordb::Vectors batch;
    batch.push_back({4.0f, 5.0f, 6.0f});
    batch.push_back({7.0f, 8.0f, 9.0f});
    batch.push_back({10.0f, 11.0f, 12.0f});
    
    vectordb::IDList ids = store.insert_batch(batch);
    assert(ids.size() == 3);
    assert(store.size() == 4);
    assert(store.contains(ids[0]));
    assert(store.contains(ids[1]));
    assert(store.contains(ids[2]));
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 4: Insert with specific ID" << std::endl;
    vectordb::idx_t custom_id = 100;
    vectordb::Vector custom_vec = {99.0f, 99.0f, 99.0f};
    bool inserted = store.insert_with_id(custom_id, custom_vec);
    assert(inserted);
    assert(store.size() == 5);
    assert(store.contains(custom_id));
    
    bool duplicate = store.insert_with_id(custom_id, custom_vec);
    assert(!duplicate);
    assert(store.size() == 5);
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 5: Remove vector" << std::endl;
    bool removed = store.remove(id1);
    assert(removed);
    assert(store.size() == 4);
    assert(!store.contains(id1));
    
    bool remove_non_existent = store.remove(id1);
    assert(!remove_non_existent);
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 6: Get all IDs" << std::endl;
    vectordb::IDList all_ids = store.get_all_ids();
    assert(all_ids.size() == 4);
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 7: Clear store" << std::endl;
    store.clear();
    assert(store.empty());
    assert(store.size() == 0);
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 8: Constructor with dimension" << std::endl;
    vectordb::VectorStore store2(8);
    assert(store2.dim() == 8);
    assert(store2.empty());
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 9: Vector pointer access" << std::endl;
    vectordb::Vector v = {1.0f, 2.0f};
    vectordb::idx_t id = store2.insert(v);
    const float_t* ptr = store2.get_vector_ptr(id);
    assert(ptr != nullptr);
    assert(ptr[0] == 1.0f);
    assert(ptr[1] == 2.0f);
    
    const float_t* null_ptr = store2.get_vector_ptr(999);
    assert(null_ptr == nullptr);
    std::cout << "   PASSED" << std::endl;
    
    std::cout << std::endl;
    std::cout << "=== All VectorStore tests PASSED ===" << std::endl;
    
    return 0;
}
