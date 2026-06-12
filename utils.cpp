#include <stdio.h>

void generate(float *img, int length) {
    srand(time(NULL));
    for (int i = 0 ; i < length; i++) {
        img[i] = rand() / 10000000.0;
    }
}

bool areEqual(float a, float b) {
  float diff = fabsf(a - b);
  float tolerance = (1 / 100.0f) * fmax(fabsf(a), fabsf(b)) + 0.01;

  return diff <= tolerance;
}

bool compare(float *A, float *B, int length) {
    for (int i = 0; i < length; i++) {
        if (!areEqual(A[i], B[i])) {
            printf("%f, %f\n\n", A[i], B[i]);
            return false;
        }
    }
    return true;
}