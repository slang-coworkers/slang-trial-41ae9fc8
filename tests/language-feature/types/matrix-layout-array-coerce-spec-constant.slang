// An array of `row_major` matrices whose length is a specialization constant converts
// to a plain array of the same length. The length is not known when the code is
// generated, so the elements are converted in a loop.

//TEST:SIMPLE(filecheck=SPIRV): -target spirv -entry computeMain -stage compute
//TEST:COMPARE_COMPUTE(filecheck-buffer=CHECK):-vk -output-using-type

// SPIRV: OpSpecConstant %int 3
// SPIRV: OpLoopMerge

[SpecializationConstant]
const int kCount = 3;

groupshared row_major float2x2 rows[kCount];

//TEST_INPUT:ubuffer(data=[0 0 0 0], stride=4):out,name=outputBuffer
RWStructuredBuffer<float> outputBuffer;

[numthreads(1, 1, 1)]
void computeMain()
{
    for (int i = 0; i < kCount; i++)
        rows[i] = float2x2(i, i + 1, i + 2, i + 3);
    GroupMemoryBarrier();

    float2x2 plain[kCount] = rows;
    float2x2 m = plain[kCount - 1];
    outputBuffer[0] = m[0][0];
    outputBuffer[1] = m[0][1];
    outputBuffer[2] = m[1][0];
    outputBuffer[3] = m[1][1];
    // CHECK: 2
    // CHECK-NEXT: 3
    // CHECK-NEXT: 4
    // CHECK-NEXT: 5
}
