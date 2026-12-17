// Arrays of matrices convert implicitly only when their matrix types differ in layout
// alone. A different element count, matrix shape or element type is still a type mismatch.

//DIAGNOSTIC_TEST:SIMPLE(diag=CHECK): -target spirv -entry main -stage compute

RWStructuredBuffer<float> outputBuffer;

[numthreads(1, 1, 1)]
void main()
{
    row_major float2x2 source[2];

    float2x2 wrongCount[3] = source;
//CHECK:                     ^^^^^^ type mismatch in expression
//CHECK:                     ^^^^^^ expected an expression of type 'matrix<float,2,2>[3]', got 'matrix<float,2,2>[2]'
    float3x2 wrongShape[2] = source;
//CHECK:                     ^^^^^^ type mismatch in expression
//CHECK:                     ^^^^^^ expected an expression of type 'matrix<float,3,2>[2]', got 'matrix<float,2,2>[2]'
    half2x2 wrongElement[2] = source;
//CHECK:                      ^^^^^^ type mismatch in expression
//CHECK:                      ^^^^^^ expected an expression of type 'matrix<half,2,2>[2]', got 'matrix<float,2,2>[2]'

    row_major float2x2 nested[2][3];
    float2x2 wrongInnerCount[2][2] = nested;
//CHECK:                             ^^^^^^ type mismatch in expression
//CHECK:                             ^^^^^^ expected an expression of type 'matrix<float,2,2>[2][2]', got 'matrix<float,2,2>[3][2]'

    outputBuffer[0] = wrongCount[0][0][0] + wrongShape[0][0][0] + wrongElement[0][0][0] +
                      wrongInnerCount[0][0][0][0];
}
