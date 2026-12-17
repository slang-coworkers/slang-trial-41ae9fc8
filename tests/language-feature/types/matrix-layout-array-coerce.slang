// An array of `row_major` or `column_major` matrices converts to an array of the same
// matrix type with a different layout, element by element, as a single matrix does.
// The values must not change: each matrix keeps its logical rows and columns.

//TEST:COMPARE_COMPUTE(filecheck-buffer=CHECK):-cpu -output-using-type
//TEST:COMPARE_COMPUTE(filecheck-buffer=CHECK):-vk -output-using-type
//TEST:COMPARE_COMPUTE(filecheck-buffer=CHECK):-cuda -output-using-type

struct Data
{
    row_major float2x2 rows[2];
    column_major float2x2 columns[2];
}

// rows    = { {{1, 2}, {3, 4}}, {{5, 6}, {7, 8}} }, stored row by row.
// columns = { {{9, 10}, {11, 12}}, {{13, 14}, {15, 16}} }, stored column by column.
//TEST_INPUT:ubuffer(data=[1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0 9.0 11.0 10.0 12.0 13.0 15.0 14.0 16.0], stride=64):name=data
RWStructuredBuffer<Data> data;

//TEST_INPUT:ubuffer(data=[0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0], stride=4):out,name=outputBuffer
RWStructuredBuffer<float> outputBuffer;

// A global constant longer than the peephole pass unrolls inside a function is still
// converted at module scope, where a loop cannot be emitted.
static const row_major float2x2 kLongRows[20] = {
    float2x2(0, 1, 2, 3), float2x2(1, 2, 3, 4), float2x2(2, 3, 4, 5),
    float2x2(3, 4, 5, 6), float2x2(4, 5, 6, 7), float2x2(5, 6, 7, 8),
    float2x2(6, 7, 8, 9), float2x2(7, 8, 9, 10), float2x2(8, 9, 10, 11),
    float2x2(9, 10, 11, 12), float2x2(10, 11, 12, 13), float2x2(11, 12, 13, 14),
    float2x2(12, 13, 14, 15), float2x2(13, 14, 15, 16), float2x2(14, 15, 16, 17),
    float2x2(15, 16, 17, 18), float2x2(16, 17, 18, 19), float2x2(17, 18, 19, 20),
    float2x2(18, 19, 20, 21), float2x2(19, 20, 21, 22)
};
static const float2x2 kLongPlain[20] = kLongRows;

float2x2 pick(float2x2 m[2], int i)
{
    return m[i];
}

float2x2 last<let N : int>(float2x2 m[N])
{
    return m[N - 1];
}

// The array length of these conversions is known only after specialization.
float2x2 convertInGeneric<let N : int>(float2x2 m[N])
{
    row_major float2x2 rows[N] = m;
    float2x2 plain[N] = rows;
    return plain[N - 1];
}

float2x2 pickLong(float2x2 m[20], int i)
{
    return m[i];
}

float2x2 pickUnsized(float2x2 m[], int i)
{
    return m[i];
}

float2x2 pickNested(float2x2 m[2][2], int i, int j)
{
    return m[i][j];
}

void write(int index, float2x2 m)
{
    outputBuffer[index * 4 + 0] = m[0][0];
    outputBuffer[index * 4 + 1] = m[0][1];
    outputBuffer[index * 4 + 2] = m[1][0];
    outputBuffer[index * 4 + 3] = m[1][1];
}

[numthreads(1, 1, 1)]
void computeMain()
{
    // A row-major buffer array passed to a plain array parameter.
    write(0, pick(data[0].rows, 1));
    // CHECK: 5
    // CHECK-NEXT: 6
    // CHECK-NEXT: 7
    // CHECK-NEXT: 8

    // A column-major buffer array passed to a generic array parameter.
    write(1, last(data[0].columns));
    // CHECK-NEXT: 13
    // CHECK-NEXT: 14
    // CHECK-NEXT: 15
    // CHECK-NEXT: 16

    // A row-major array initializes a plain local array, which is then assigned
    // a column-major array.
    float2x2 local[2] = data[0].rows;
    write(2, local[0]);
    // CHECK-NEXT: 1
    // CHECK-NEXT: 2
    // CHECK-NEXT: 3
    // CHECK-NEXT: 4
    local = data[0].columns;
    write(3, local[0]);
    // CHECK-NEXT: 9
    // CHECK-NEXT: 10
    // CHECK-NEXT: 11
    // CHECK-NEXT: 12

    row_major float2x2 rowLocal[2] = local;
    write(4, rowLocal[1]);
    // CHECK-NEXT: 13
    // CHECK-NEXT: 14
    // CHECK-NEXT: 15
    // CHECK-NEXT: 16

    // A nested row-major array passed to a plain nested array parameter.
    row_major float2x2 nested[2][2] = { data[0].rows, { local[1], local[0] } };
    write(5, pickNested(nested, 1, 0));
    // CHECK-NEXT: 13
    // CHECK-NEXT: 14
    // CHECK-NEXT: 15
    // CHECK-NEXT: 16
    write(6, pickNested(nested, 0, 1));
    // CHECK-NEXT: 5
    // CHECK-NEXT: 6
    // CHECK-NEXT: 7
    // CHECK-NEXT: 8

    // A row-major buffer array passed to an unsized array parameter.
    write(7, pickUnsized(data[0].rows, 0));
    // CHECK-NEXT: 1
    // CHECK-NEXT: 2
    // CHECK-NEXT: 3
    // CHECK-NEXT: 4

    write(8, convertInGeneric(local));
    // CHECK-NEXT: 13
    // CHECK-NEXT: 14
    // CHECK-NEXT: 15
    // CHECK-NEXT: 16

    // An array longer than the peephole pass unrolls is converted in a loop.
    row_major float2x2 longRows[20];
    for (int i = 0; i < 20; i++)
        longRows[i] = float2x2(i, i + 1, i + 2, i + 3);
    write(9, pickLong(longRows, 17));
    // CHECK-NEXT: 17
    // CHECK-NEXT: 18
    // CHECK-NEXT: 19
    // CHECK-NEXT: 20

    write(10, kLongPlain[19]);
    // CHECK-NEXT: 19
    // CHECK-NEXT: 20
    // CHECK-NEXT: 21
    // CHECK-NEXT: 22
}
