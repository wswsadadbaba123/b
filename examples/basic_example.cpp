#include <vectordb/vectordb.h>
#include <iostream>
#include <random>
#include <iomanip>

vectordb::Vector generate_random_vector(size_t dim, std::mt19937& rng) {
    vectordb::Vector vec(dim);
    std::uniform_real_distribution<float_t> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < dim; ++i) {
        vec[i] = dist(rng);
    }
    return vec;
}

int main() {
    std::cout << "=== VectorDB Basic Example ===" << std::endl;
    std::cout << std::endl;
    
    const size_t DIMENSION = 128;
    const size_t NUM_VECTORS = 1000;
    const size_t TOP_K = 5;
    
    std::random_device rd;
    std::mt19937 rng(rd());
    
    vectordb::DatabaseConfig config;
    config.dimension = DIMENSION;
    config.index_type = vectordb::IndexType::BRUTE_FORCE;
    
    vectordb::VectorDatabase db(config);
    
    std::cout << "1. Inserting " << NUM_VECTORS << " random vectors..." << std::endl;
    
    vectordb::Vectors vectors;
    vectors.reserve(NUM_VECTORS);
    
    for (size_t i = 0; i < NUM_VECTORS; ++i) {
        vectors.push_back(generate_random_vector(DIMENSION, rng));
    }
    
    vectordb::IDList ids = db.insert_batch(vectors);
    std::cout << "   Inserted " << ids.size() << " vectors with IDs: " 
              << ids[0] << " ~ " << ids.back() << std::endl;
    std::cout << std::endl;
    
    vectordb::Vector query = generate_random_vector(DIMENSION, rng);
    
    std::cout << "2. Performing Top-" << TOP_K << " similarity search (L2 distance)..." << std::endl;
    
    vectordb::SearchResults results = db.search(query, TOP_K);
    
    std::cout << "   Found " << results.size() << " results:" << std::endl;
    std::cout << "   " << std::setw(8) << "ID" 
              << std::setw(20) << "Distance" << std::endl;
    std::cout << "   " << std::string(28, '-') << std::endl;
    
    for (const auto& result : results) {
        std::cout << "   " << std::setw(8) << result.id 
                  << std::setw(20) << std::fixed << std::setprecision(6) << result.distance 
                  << std::endl;
    }
    std::cout << std::endl;
    
    std::cout << "3. Verifying the first result distance..." << std::endl;
    
    vectordb::Vector first_vec;
    db.get_vector(results[0].id, first_vec);
    
    float_t manual_dist = vectordb::Distance::l2_distance(query, first_vec);
    std::cout << "   Manual calculation: " << manual_dist << std::endl;
    std::cout << "   Search result:      " << results[0].distance << std::endl;
    std::cout << "   Difference:         " << std::abs(manual_dist - results[0].distance) << std::endl;
    std::cout << std::endl;
    
    std::cout << "4. Testing remove operation..." << std::endl;
    vectordb::idx_t id_to_remove = ids[0];
    bool removed = db.remove(id_to_remove);
    std::cout << "   Removed vector ID " << id_to_remove << ": " << (removed ? "success" : "failed") << std::endl;
    std::cout << "   Current database size: " << db.size() << std::endl;
    std::cout << std::endl;
    
    std::cout << "5. Database statistics:" << std::endl;
    std::cout << "   Dimension:    " << db.dim() << std::endl;
    std::cout << "   Size:         " << db.size() << std::endl;
    std::cout << "   Empty:        " << (db.empty() ? "yes" : "no") << std::endl;
    std::cout << "   Index type:   " << (db.index_type() == vectordb::IndexType::BRUTE_FORCE ? "BruteForce" : "HNSW") << std::endl;
    std::cout << std::endl;
    
    std::cout << "=== Basic Example Complete ===" << std::endl;
    
    return 0;
}
