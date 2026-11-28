import XCTest
import LynxWebGPUCore
import LynxWebGPUConformance

/// Buffer contents where Dawn's alignment rules meet ranges that do not follow them.
///
/// Dawn hands out a mapped range only at an offset that is a multiple of 8 with a size that is a
/// multiple of 4, and copies between buffers in 4-byte units. The wire has no such rule for
/// `createBuffer`'s initial data or for `readBuffer`'s range (the Metal runtime serves any range), so
/// the backend widens to Dawn's bounds and cuts the caller's bytes back out. Asking Dawn for the
/// caller's range as it is loses the data **without an error at the call** — the initial data is
/// dropped, and a readback comes back as zeros reported as success.
final class DawnBufferTests: XCTestCase {

    private static let mapRead = 0x0001
    private static let copySrc = 0x0004
    private static let copyDst = 0x0008
    private static let index = 0x0010

    /// Ranges that break each rule in turn: an offset off the 8- and 4-byte grids, a size off the
    /// 4-byte grid, both at once, and ranges ending exactly at the end of the buffer.
    private static let ranges: [(offset: Int, size: Int)] = [(3, 6), (0, 5), (13, 3), (4, 8), (15, 1), (9, 7)]

    private func makeHarness() throws -> ConformanceHarness {
        try ConformanceHarness(runtime: try DawnWebGPURuntime(), canvas: "buffers", width: 8, height: 8)
    }

    func test_initialDataWhoseLengthIsNotAMultipleOf4IsWritten() throws {
        let harness = try makeHarness()
        // A 6-byte index list in an 8-byte buffer.
        try harness.executeExpectingSuccess([
            ["op": "createBuffer", "id": 1, "size": 8, "usage": Self.index | Self.copySrc,
             "data": Data([1, 2, 3, 4, 5, 6])],
        ], present: false)
        let bytes = try harness.readBufferSync(handle: 1)
        XCTAssertEqual(Array(bytes), [1, 2, 3, 4, 5, 6, 0, 0])
        // Nothing was reported behind the call either — a deferred error would fail this batch.
        try harness.executeExpectingSuccess([["op": "unmapBuffer", "buffer": 1]], present: false)
    }

    /// No `MAP_READ`: the read goes through a staging buffer, so the copy is what has to be widened.
    func test_aRangeThatIsNotAlignedReadsBackThroughStaging() throws {
        try expectEveryRangeReadsBack(usage: Self.copySrc | Self.copyDst)
    }

    /// `MAP_READ`: the buffer itself is mapped, so the mapped range is what has to be widened.
    func test_aRangeThatIsNotAlignedReadsBackFromAMappableBuffer() throws {
        try expectEveryRangeReadsBack(usage: Self.mapRead | Self.copyDst)
    }

    private func expectEveryRangeReadsBack(
        usage: Int, file: StaticString = #filePath, line: UInt = #line
    ) throws {
        let harness = try makeHarness()
        let contents = Data((1...16).map { UInt8($0) })
        try harness.executeExpectingSuccess([
            ["op": "createBuffer", "id": 1, "size": 16, "usage": usage],
            ["op": "writeBuffer", "buffer": 1, "data": contents],
        ], present: false)
        for (offset, size) in Self.ranges {
            let bytes = try harness.readBufferSync(handle: 1, offset: offset, size: size)
            XCTAssertEqual(
                Array(bytes), Array(contents[offset..<(offset + size)]),
                "offset \(offset), size \(size)", file: file, line: line
            )
            // The read leaves the buffer mapped on the wire; unmapping also surfaces any error Dawn
            // reported behind the read (a rejected staging copy arrives here, not at the read).
            try harness.executeExpectingSuccess([["op": "unmapBuffer", "buffer": 1]], present: false)
        }
    }

    /// The last `size % 4` bytes of a buffer whose size is not a multiple of 4 are out of Dawn's reach
    /// (a limit — see `DawnBackend.readBuffer`). A range that needs them is refused by name, not
    /// answered with zeros, and nothing Dawn would reject is sent to it; the rest of the buffer reads.
    func test_theUnreachableTailOfAnUnalignedBufferIsRefusedNotZeroed() throws {
        let harness = try makeHarness()
        try harness.executeExpectingSuccess([
            ["op": "createBuffer", "id": 1, "size": 6, "usage": Self.copySrc | Self.copyDst],
            ["op": "createBuffer", "id": 2, "size": 6, "usage": Self.mapRead | Self.copyDst],
            ["op": "writeBuffer", "buffer": 1, "data": Data([9, 8, 7, 6])],
            ["op": "writeBuffer", "buffer": 2, "data": Data([9, 8, 7, 6])],
        ], present: false)
        for handle in [1, 2] {
            XCTAssertThrowsError(try harness.readBufferSync(handle: handle), "buffer \(handle)") { error in
                XCTAssertTrue("\(error)".contains("not a multiple of 4"), "buffer \(handle): \(error)")
            }
            // The failed read left the buffer unmapped, and the part Dawn can reach still reads.
            let bytes = try harness.readBufferSync(handle: handle, offset: 1, size: 3)
            XCTAssertEqual(Array(bytes), [8, 7, 6], "buffer \(handle)")
            // An error Dawn reported behind either read would fail this batch.
            try harness.executeExpectingSuccess([["op": "unmapBuffer", "buffer": handle]], present: false)
            // An empty range has nothing to fetch — even one that starts inside the tail.
            XCTAssertEqual(try harness.readBufferSync(handle: handle, offset: 6, size: 0).count, 0, "buffer \(handle)")
            try harness.executeExpectingSuccess([["op": "unmapBuffer", "buffer": handle]], present: false)
        }
    }
}
