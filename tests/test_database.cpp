#include <vectordb/vectordb.h>
#include <cassert>
#include <iostream>
#include <cmath>
#include <fstream>
#include <thread>
#include <atomic>

int main() {
    std::cout << "=== Testing VectorDatabase ===" << std::endl;
    
    std::cout << "Test 1: Default constructor" << std::endl;
    
    vectordb::VectorDatabase db;
    assert(db.empty());
    assert(db.size() == 0);
    assert(db.dim() == 0);
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 2: Constructor with config" << std::endl;
    
    vectordb::DatabaseConfig config;
    config.dimension = 8;
    config.index_type = vectordb::IndexType::BRUTE_FORCE;
    
    vectordb::VectorDatabase db2(config);
    assert(db2.dim() == 8);
    assert(db2.index_type() == vectordb::IndexType::BRUTE_FORCE);
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 3: Single insert and search" << std::endl;
    
    vectordb::Vector v1 = {0.0f, 0.0f, 0.0f, 0.0f};
    vectordb::idx_t id1 = db2.insert(v1);
    
    assert(db2.size() == 1);
    assert(!db2.empty());
    
    vectordb::Vector query = {0.0f, 0.0f, 0.0f, 0.0f};
    vectordb::SearchResults results = db2.search(query, 1);
    
    assert(results.size() == 1);
    assert(results[0].id == id1);
    assert(results[0].distance == 0.0f);
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 4: Batch insert" << std::endl;
    
    vectordb::Vectors batch;
    batch.push_back({1.0f, 0.0f, 0.0f, 0.0f});
    batch.push_back({0.0f, 1.0f, 0.0f, 0.0f});
    batch.push_back({0.0f, 0.0f, 1.0f, 0.0f});
    batch.push_back({0.0f, 0.0f, 0.0f, 1.0f});
    
    vectordb::IDList ids = db2.insert_batch(batch);
    assert(ids.size() == 4);
    assert(db2.size() == 5);
    std::cout << "   PASSED (inserted " << ids.size() << " vectors)" << std::endl;
    
    std::cout << "Test 5: Insert with specific ID" << std::endl;
    
    vectordb::idx_t custom_id = 999;
    vectordb::Vector custom_vec = {5.0f, 5.0f, 5.0f, 5.0f};
    bool inserted = db2.insert_with_id(custom_id, custom_vec);
    
    assert(inserted);
    assert(db2.size() == 6);
    
    vectordb::Vector retrieved;
    assert(db2.get_vector(custom_id, retrieved));
    assert(retrieved.size() == 4);
    assert(retrieved[0] == 5.0f);
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 6: Remove vector" << std::endl;
    
    bool removed = db2.remove(id1);
    assert(removed);
    assert(db2.size() == 5);
    
    bool not_found = db2.get_vector(id1, retrieved);
    assert(!not_found);
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 7: Rebuild index to HNSW" << std::endl;
    
    assert(db2.index_type() == vectordb::IndexType::BRUTE_FORCE);
    
    db2.rebuild_index(vectordb::IndexType::HNSW);
    assert(db2.index_type() == vectordb::IndexType::HNSW);
    
    vectordb::SearchResults after_rebuild = db2.search(query, 3);
    assert(after_rebuild.size() > 0);
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 8: Raw pointer search" << std::endl;
    
    float_t raw_query[] = {1.0f, 0.0f, 0.0f, 0.0f};
    vectordb::SearchResults raw_results = db2.search(raw_query, 1, 4);
    assert(raw_results.size() == 1);
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 9: Clear database" << std::endl;
    
    db2.clear();
    assert(db2.empty());
    assert(db2.size() == 0);
    
    vectordb::SearchResults after_clear = db2.search(query, 1);
    assert(after_clear.empty());
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 10: Persistence - save and load" << std::endl;
    
    const std::string db_file = "test_database.vectordb";
    
    vectordb::DatabaseConfig save_config;
    save_config.dimension = 4;
    save_config.index_type = vectordb::IndexType::BRUTE_FORCE;
    
    vectordb::VectorDatabase save_db(save_config);
    save_db.insert({1.0f, 2.0f, 3.0f, 4.0f});
    save_db.insert({5.0f, 6.0f, 7.0f, 8.0f});
    save_db.insert({9.0f, 10.0f, 11.0f, 12.0f});
    
    bool saved = save_db.save(db_file);
    assert(saved);
    std::cout << "   Saved successfully" << std::endl;
    
    vectordb::VectorDatabase load_db;
    bool loaded = load_db.load(db_file);
    assert(loaded);
    assert(load_db.size() == 3);
    assert(load_db.dim() == 4);
    std::cout << "   Loaded successfully" << std::endl;
    
    vectordb::Vector load_query = {1.0f, 2.0f, 3.0f, 4.0f};
    vectordb::SearchResults load_results = load_db.search(load_query, 1);
    assert(load_results.size() == 1);
    assert(load_results[0].distance == 0.0f);
    std::cout << "   Verification passed" << std::endl;
    
    std::remove(db_file.c_str());
    std::remove((db_file + ".index").c_str());
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 11: Concurrent queries" << std::endl;
    
    const size_t num_threads = 2;
    const size_t queries_per_thread = 50;
    
    vectordb::DatabaseConfig concurrent_config;
    concurrent_config.dimension = 8;
    concurrent_config.index_type = vectordb::IndexType::BRUTE_FORCE;
    
    vectordb::VectorDatabase concurrent_db(concurrent_config);
    
    for (size_t i = 0; i < 100; ++i) {
        vectordb::Vector vec(8, static_cast<float_t>(i));
        concurrent_db.insert(vec);
    }
    
    std::atomic<size_t> total_queries(0);
    
    auto query_worker = [&](size_t thread_id) {
        for (size_t i = 0; i < queries_per_thread; ++i) {
            vectordb::Vector query(8, static_cast<float_t>(thread_id * 10 + i));
            vectordb::SearchResults results = concurrent_db.search(query, 3);
            if (results.size() > 0) {
                total_queries.fetch_add(1);
            }
        }
    };
    
    std::vector<std::thread> threads;
    for (size_t i = 0; i < num_threads; ++i) {
        threads.emplace_back(query_worker, i);
    }
    
    for (auto& t : threads) {
        t.join();
    }
    
    assert(total_queries == num_threads * queries_per_thread);
    std::cout << "   PASSED (" << total_queries << " concurrent queries completed)" << std::endl;
    
    std::cout << std::endl;
    std::cout << "=== All VectorDatabase tests PASSED ===" << std::endl;
    
    return 0;
}
