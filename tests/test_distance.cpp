#include <vectordb/vectordb.h>
#include <cassert>
#include <iostream>
#include <cmath>

int main() {
    std::cout << "=== Testing Distance ===" << std::endl;
    
    std::cout << "Test 1: L2 distance - identical vectors" << std::endl;
    vectordb::Vector v1 = {1.0f, 2.0f, 3.0f};
    vectordb::Vector v2 = {1.0f, 2.0f, 3.0f};
    
    float_t dist = vectordb::Distance::l2_distance(v1, v2);
    assert(std::abs(dist - 0.0f) < 1e-6);
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 2: L2 distance - different vectors" << std::endl;
    vectordb::Vector v3 = {4.0f, 6.0f, 8.0f};
    float_t dist2 = vectordb::Distance::l2_distance(v1, v3);
    
    float_t expected = std::sqrt(
        (1.0f - 4.0f) * (1.0f - 4.0f) +
        (2.0f - 6.0f) * (2.0f - 6.0f) +
        (3.0f - 8.0f) * (3.0f - 8.0f)
    );
    assert(std::abs(dist2 - expected) < 1e-6);
    std::cout << "   PASSED (distance: " << dist2 << ")" << std::endl;
    
    std::cout << "Test 3: L2 squared distance" << std::endl;
    float_t squared = vectordb::Distance::l2_distance_squared(v1, v3);
    float_t expected_squared = (1.0f - 4.0f) * (1.0f - 4.0f) +
                                (2.0f - 6.0f) * (2.0f - 6.0f) +
                                (3.0f - 8.0f) * (3.0f - 8.0f);
    assert(std::abs(squared - expected_squared) < 1e-6);
    assert(std::abs(std::sqrt(squared) - expected) < 1e-6);
    std::cout << "   PASSED (squared: " << squared << ")" << std::endl;
    
    std::cout << "Test 4: Raw pointer interface" << std::endl;
    float_t raw1[] = {0.0f, 0.0f, 0.0f};
    float_t raw2[] = {3.0f, 4.0f, 0.0f};
    
    float_t raw_dist = vectordb::Distance::l2_distance(raw1, raw2, 3);
    assert(std::abs(raw_dist - 5.0f) < 1e-6);
    
    float_t raw_squared = vectordb::Distance::l2_distance_squared(raw1, raw2, 3);
    assert(std::abs(raw_squared - 25.0f) < 1e-6);
    std::cout << "   PASSED (3-4-5 triangle test)" << std::endl;
    
    std::cout << "Test 5: Single dimension" << std::endl;
    vectordb::Vector single1 = {5.0f};
    vectordb::Vector single2 = {-3.0f};
    
    float_t single_dist = vectordb::Distance::l2_distance(single1, single2);
    assert(std::abs(single_dist - 8.0f) < 1e-6);
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 6: Commutativity" << std::endl;
    vectordb::Vector a = {1.5f, 2.5f, 3.5f};
    vectordb::Vector b = {4.5f, 5.5f, 6.5f};
    
    float_t dist_ab = vectordb::Distance::l2_distance(a, b);
    float_t dist_ba = vectordb::Distance::l2_distance(b, a);
    assert(std::abs(dist_ab - dist_ba) < 1e-6);
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 7: Zero vector" << std::endl;
    vectordb::Vector zero = {0.0f, 0.0f, 0.0f, 0.0f};
    vectordb::Vector non_zero = {1.0f, 2.0f, 3.0f, 4.0f};
    
    float_t dist_zero = vectordb::Distance::l2_distance(zero, non_zero);
    float_t expected_zero = std::sqrt(1.0f + 4.0f + 9.0f + 16.0f);
    assert(std::abs(dist_zero - expected_zero) < 1e-6);
    std::cout << "   PASSED" << std::endl;
    
    std::cout << "Test 8: SearchResult struct" << std::endl;
    vectordb::SearchResult r1(1, 0.5f);
    vectordb::SearchResult r2(2, 0.3f);
    vectordb::SearchResult r3(3, 0.7f);
    
    assert(r2 < r1);
    assert(r2 < r3);
    assert(r1 < r3);
    std::cout << "   PASSED" << std::endl;
    
    std::cout << std::endl;
    std::cout << "=== All Distance tests PASSED ===" << std::endl;
    
    return 0;
}
