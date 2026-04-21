#include <vectordb/vectordb.h>
#include <iostream>
#include <random>
#include <thread>
#include <vector>
#include <atomic>
#include <chrono>
#include <iomanip>
#include <mutex>

vectordb::Vector generate_random_vector(size_t dim, std::mt19937& rng) {
    vectordb::Vector vec(dim);
    std::uniform_real_distribution<float_t> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < dim; ++i) {
        vec[i] = dist(rng);
    }
    return vec;
}

int main() {
    std::cout << "=== Concurrent Example ===" << std::endl;
    std::cout << std::endl;
    
    const size_t DIMENSION = 128;
    const size_t INITIAL_VECTORS = 5000;
    const size_t NUM_THREADS = 4;
    const size_t QUERIES_PER_THREAD = 100;
    const size_t TOP_K = 10;
    
    std::cout << "1. Creating database with HNSW index..." << std::endl;
    
    vectordb::DatabaseConfig config;
    config.dimension = DIMENSION;
    config.index_type = vectordb::IndexType::HNSW;
    config.hnsw_config.M = 16;
    config.hnsw_config.ef_construction = 100;
    config.hnsw_config.ef_search = 50;
    
    vectordb::VectorDatabase db(config);
    
    std::cout << "2. Inserting initial " << INITIAL_VECTORS << " vectors..." << std::endl;
    
    std::random_device rd;
    std::mt19937 rng(rd());
    
    vectordb::Vectors vectors;
    vectors.reserve(INITIAL_VECTORS);
    
    for (size_t i = 0; i < INITIAL_VECTORS; ++i) {
        vectors.push_back(generate_random_vector(DIMENSION, rng));
    }
    
    vectordb::IDList ids = db.insert_batch(vectors);
    std::cout << "   Inserted " << ids.size() << " vectors" << std::endl;
    std::cout << "   Database size: " << db.size() << std::endl;
    std::cout << std::endl;
    
    std::cout << "3. Testing concurrent queries (" << NUM_THREADS << " threads, " 
              << QUERIES_PER_THREAD << " queries each)..." << std::endl;
    
    std::atomic<size_t> total_queries(0);
    std::atomic<size_t> total_results(0);
    std::atomic<double> total_time(0.0);
    std::mutex cout_mutex;
    
    auto query_worker = [&](size_t thread_id) {
        std::mt19937 local_rng(rd());
        
        auto start = std::chrono::high_resolution_clock::now();
        
        for (size_t i = 0; i < QUERIES_PER_THREAD; ++i) {
            vectordb::Vector query = generate_random_vector(DIMENSION, local_rng);
            vectordb::SearchResults results = db.search(query, TOP_K);
            
            total_results.fetch_add(results.size());
            total_queries.fetch_add(1);
        }
        
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
        
        total_time.fetch_add(duration);
        
        std::lock_guard<std::mutex> lock(cout_mutex);
        std::cout << "   Thread " << thread_id << ": completed " << QUERIES_PER_THREAD 
                  << " queries in " << duration << " ms" << std::endl;
    };
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    std::vector<std::thread> query_threads;
    for (size_t i = 0; i < NUM_THREADS; ++i) {
        query_threads.emplace_back(query_worker, i);
    }
    
    for (auto& t : query_threads) {
        t.join();
    }
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto total_duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time).count();
    
    std::cout << std::endl;
    std::cout << "4. Concurrent query statistics:" << std::endl;
    std::cout << "   Total queries:     " << total_queries << std::endl;
    std::cout << "   Total results:     " << total_results << std::endl;
    std::cout << "   Elapsed time:      " << total_duration << " ms" << std::endl;
    std::cout << "   Throughput:        " << std::fixed << std::setprecision(2)
              << (total_queries * 1000.0 / total_duration) << " queries/sec" << std::endl;
    std::cout << "   Average per query: " << std::fixed << std::setprecision(2)
              << (total_duration * 1000.0 / total_queries) << " us" << std::endl;
    std::cout << std::endl;
    
    std::cout << "5. Testing mixed read/write concurrency..." << std::endl;
    
    std::atomic<size_t> insert_count(0);
    std::atomic<size_t> search_count(0);
    
    auto insert_worker = [&](size_t num_inserts) {
        std::mt19937 local_rng(rd());
        for (size_t i = 0; i < num_inserts; ++i) {
            vectordb::Vector vec = generate_random_vector(DIMENSION, local_rng);
            db.insert(vec);
            insert_count.fetch_add(1);
            
            if (i % 10 == 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
        }
    };
    
    auto search_worker = [&](size_t num_searches) {
        std::mt19937 local_rng(rd());
        for (size_t i = 0; i < num_searches; ++i) {
            vectordb::Vector query = generate_random_vector(DIMENSION, local_rng);
            vectordb::SearchResults results = db.search(query, TOP_K);
            search_count.fetch_add(1);
        }
    };
    
    const size_t MIXED_INSERTS = 100;
    const size_t MIXED_SEARCHES = 500;
    
    auto mixed_start = std::chrono::high_resolution_clock::now();
    
    std::thread inserter(insert_worker, MIXED_INSERTS);
    
    std::vector<std::thread> searchers;
    for (size_t i = 0; i < 2; ++i) {
        searchers.emplace_back(search_worker, MIXED_SEARCHES / 2);
    }
    
    inserter.join();
    for (auto& t : searchers) {
        t.join();
    }
    
    auto mixed_end = std::chrono::high_resolution_clock::now();
    auto mixed_duration = std::chrono::duration_cast<std::chrono::milliseconds>(mixed_end - mixed_start).count();
    
    std::cout << "   Mixed operations completed in " << mixed_duration << " ms" << std::endl;
    std::cout << "   Inserts:  " << insert_count << std::endl;
    std::cout << "   Searches: " << search_count << std::endl;
    std::cout << std::endl;
    
    std::cout << "6. Final database statistics:" << std::endl;
    std::cout << "   Dimension:    " << db.dim() << std::endl;
    std::cout << "   Size:         " << db.size() << std::endl;
    std::cout << "   Index type:   HNSW" << std::endl;
    std::cout << "   Empty:        " << (db.empty() ? "yes" : "no") << std::endl;
    std::cout << std::endl;
    
    std::cout << "=== Concurrent Example Complete ===" << std::endl;
    
    return 0;
}
