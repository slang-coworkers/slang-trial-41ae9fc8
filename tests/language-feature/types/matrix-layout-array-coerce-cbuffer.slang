// A `row_major` array of matrices in a constant buffer can be passed to a plain
// sized or unsized array parameter of the same matrix type, under either default
// matrix layout.

//TEST:COMPARE_COMPUTE(filecheck-buffer=CHECK):-cpu -output-using-type
//TEST:COMPARE_COMPUTE(filecheck-buffer=CHECK):-vk -output-using-type
//TEST:COMPARE_COMPUTE(filecheck-buffer=CHECK):-vk -output-using-type -Xslang -matrix-layout-row-major
//TEST:COMPARE_COMPUTE(filecheck-buffer=CHECK):-cuda -output-using-type
//TEST:SIMPLE(filecheck=SPIRV): -target spirv -entry vertexMain -stage vertex
//TEST:SIMPLE(filecheck=HLSL): -target hlsl -entry vertexMain -stage vertex
//TEST:SIMPLE(filecheck=GLSL): -target glsl -entry vertexMain -stage vertex
//TEST:SIMPLE(filecheck=METAL): -target metal -entry vertexMain -stage vertex

// SPIRV: OpEntryPoint Vertex
// HLSL: float4 vertexMain(
// GLSL: void main()
// METAL: vertex

// bones[0] has the rows {1, 2, 3, 4} ... {13, 14, 15, 16}, and bones[1] the rows
// {17, 18, 19, 20} ... {29, 30, 31, 32}, stored row by row.
//TEST_INPUT:cbuffer(data=[1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0 9.0 10.0 11.0 12.0 13.0 14.0 15.0 16.0 17.0 18.0 19.0 20.0 21.0 22.0 23.0 24.0 25.0 26.0 27.0 28.0 29.0 30.0 31.0 32.0]):name=Skin
cbuffer Skin
{
    row_major float4x4 bones[2];
}

//TEST_INPUT:ubuffer(data=[0 0 0 0 0 0 0 0], stride=4):out,name=outputBuffer
RWStructuredBuffer<float> outputBuffer;

float4 row(float4x4 b[2], int i, int r)
{
    return b[i][r];
}

float4 rowUnsized(float4x4 b[], int i, int r)
{
    return b[i][r];
}

[numthreads(1, 1, 1)]
void computeMain()
{
    float4 r0 = row(bones, 1, 2);
    float4 r1 = rowUnsized(bones, 0, 3);
    for (int i = 0; i < 4; i++)
    {
        outputBuffer[i] = r0[i];
        outputBuffer[4 + i] = r1[i];
    }
    // CHECK: 25
    // CHECK-NEXT: 26
    // CHECK-NEXT: 27
    // CHECK-NEXT: 28
    // CHECK-NEXT: 13
    // CHECK-NEXT: 14
    // CHECK-NEXT: 15
    // CHECK-NEXT: 16
}

float3 skin(float4x4 b[2], uint i, float3 p)
{
    return mul(float4(p, 1), b[i]).xyz;
}

float3 skinUnsized(float4x4 b[], uint i, float3 p)
{
    return mul(float4(p, 1), b[i]).xyz;
}

[shader("vertex")]
float4 vertexMain(float3 p : POSITION, uint i : BLENDINDICES) : SV_Position
{
    return float4(skin(bones, i, p) + skinUnsized(bones, i, p), 1);
}
