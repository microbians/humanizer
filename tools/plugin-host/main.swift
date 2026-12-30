// Command line host for Audio Unit instruments: list them, read and set every parameter,
// load Logic patches and play MIDI files into WAV without a DAW.
import AppKit
import AVFoundation
import CoreAudioKit

let usage = """
plugin-host list [text]                       installed instruments
plugin-host params <instrument> [options]     every parameter: address, name, value, range, unit
plugin-host render <instrument> <in.mid> <out.wav> [options]
plugin-host edit <instrument> <out.aupreset> [options]   open its window, with sound; closing it saves the state
plugin-host drop <instrument> <file> <out.aupreset> [options]   hand it a file as if dragged onto
                                              its window (a Kontakt .nki), wait for it, save the state
plugin-host save <instrument> <out.aupreset> [options]   save the state after applying the options
plugin-host patch <file.patch>                plugins stored in a Logic patch

<instrument>: part of its name ("Kontakt 8"), or a .patch / .aupreset file, which also brings its state.
options:
  --state <file.aupreset|file.patch>   start from this state
  --set <name|address>=<value>         set a parameter; repeat for more
  --automate <file.json>               {"<name|address>": [[seconds, value], ...]}, straight lines between points
  --channel <1-16>                     send every note and controller on this channel
  --settle <seconds>                   time to load samples before playing (default 6)
  --tail <seconds>                     time kept after the last event (default 3)
  --rate <hz>                          sample rate (default 48000)
  --match <text>                       with params: only names containing this text
"""

struct Failure: Error { let message: String }

func quit(_ code: Int32) -> Never {
    fflush(stdout)
    _exit(code)  // some plugins crash in their global destructors
}

// MARK: Stored states

/// Plugin states inside a Logic patch: each one is an XML property list within #Root.cst.
func patchStates(_ url: URL) throws -> [[String: Any]] {
    let bytes = try Data(contentsOf: url.appendingPathComponent("#Root.cst"))
    let opening = Data("<?xml".utf8), closing = Data("</plist>".utf8)
    var states: [[String: Any]] = [], from = bytes.startIndex
    while let start = bytes.range(of: opening, in: from..<bytes.endIndex),
          let end = bytes.range(of: closing, in: start.upperBound..<bytes.endIndex) {
        let block = bytes.subdata(in: start.lowerBound..<end.upperBound)
        if let state = try? PropertyListSerialization.propertyList(from: block, format: nil) as? [String: Any],
           state["subtype"] != nil {
            states.append(state)
        }
        from = end.upperBound
    }
    return states
}

func isInstrument(_ state: [String: Any]) -> Bool {
    (state["type"] as? NSNumber)?.uint32Value == kAudioUnitType_MusicDevice
}

func readState(_ path: String) throws -> [String: Any] {
    let url = URL(fileURLWithPath: path)
    if url.pathExtension == "patch" {
        guard let state = try patchStates(url).first(where: isInstrument) else {
            throw Failure(message: "\(path) holds no instrument state")
        }
        return state
    }
    guard let state = try PropertyListSerialization.propertyList(from: Data(contentsOf: url), format: nil) as? [String: Any]
    else { throw Failure(message: "\(path) is not a plugin state") }
    return state
}

// MARK: Finding and loading

func instruments(_ text: String = "") -> [AVAudioUnitComponent] {
    AVAudioUnitComponentManager.shared().components { component, _ in
        component.audioComponentDescription.componentType == kAudioUnitType_MusicDevice
            && (text.isEmpty || "\(component.manufacturerName) \(component.name)".localizedCaseInsensitiveContains(text))
    }
}

func pump(_ seconds: Double) {
    RunLoop.main.run(until: Date(timeIntervalSinceNow: seconds))
}

func load(_ name: String, statePath: String?) throws -> AVAudioUnit {
    let isFile = FileManager.default.fileExists(atPath: name)
    let state = try (statePath ?? (isFile ? name : nil)).map(readState)
    let component: AVAudioUnitComponent
    if isFile, let state {
        let code = { (key: String) in (state[key] as? NSNumber)?.uint32Value ?? 0 }
        let wanted = AudioComponentDescription(componentType: code("type"), componentSubType: code("subtype"),
                                               componentManufacturer: code("manufacturer"), componentFlags: 0, componentFlagsMask: 0)
        guard let found = AVAudioUnitComponentManager.shared().components(matching: wanted).first else {
            throw Failure(message: "the plugin of \(name) is not installed")
        }
        component = found
    } else {
        let found = instruments(name)
        guard let first = found.first(where: { $0.name.caseInsensitiveCompare(name) == .orderedSame }) ?? found.first else {
            throw Failure(message: "no instrument matches \"\(name)\"")
        }
        component = first
    }
    var unit: AVAudioUnit?, problem: Error?, done = false
    AVAudioUnit.instantiate(with: component.audioComponentDescription, options: []) { unit = $0; problem = $1; done = true }
    let limit = Date(timeIntervalSinceNow: 60)
    while !done && Date() < limit { pump(0.05) }
    guard let unit else { throw problem ?? Failure(message: "\(component.name) did not load in 60 s") }
    if let state { unit.auAudioUnit.fullState = state }
    return unit
}

// MARK: Parameters

extension AUParameter {
    /// Kontakt pads its names with zero bytes.
    var name: String { displayName.trimmingCharacters(in: CharacterSet(charactersIn: "\0 ")) }
}

struct Parameters {
    let all: [AUParameter]

    init(_ unit: AVAudioUnit) { all = unit.auAudioUnit.parameterTree?.allParameters ?? [] }

    func find(_ key: String) throws -> AUParameter {
        if let address = UInt64(key), let found = all.first(where: { $0.address == address }) { return found }
        let same = all.filter { $0.name.caseInsensitiveCompare(key) == .orderedSame }
        guard same.count == 1 else {
            throw Failure(message: same.isEmpty ? "no parameter \"\(key)\"" : "\"\(key)\" names \(same.count) parameters: use the address")
        }
        return same[0]
    }

    func set(_ parameter: AUParameter, _ value: Double) {
        parameter.value = AUValue(min(max(value, Double(parameter.minValue)), Double(parameter.maxValue)))
    }
}

// MARK: MIDI

struct Event { let seconds: Double; let bytes: [UInt8] }

func readMIDI(_ path: String, channel: UInt8?) throws -> [Event] {
    var sequence: MusicSequence?
    NewMusicSequence(&sequence)
    guard let sequence, MusicSequenceFileLoad(sequence, URL(fileURLWithPath: path) as CFURL, .midiType, []) == noErr else {
        throw Failure(message: "cannot read \(path)")
    }
    var events: [Event] = [], tracks: UInt32 = 0
    let seconds = { (beat: MusicTimeStamp) -> Double in
        var time = Float64(0)
        MusicSequenceGetSecondsForBeats(sequence, beat, &time)
        return time
    }
    MusicSequenceGetTrackCount(sequence, &tracks)
    for index in 0..<tracks {
        var track: MusicTrack?, iterator: MusicEventIterator?, more = DarwinBoolean(false)
        MusicSequenceGetIndTrack(sequence, index, &track)
        guard let track else { continue }
        NewMusicEventIterator(track, &iterator)
        guard let iterator else { continue }
        MusicEventIteratorHasCurrentEvent(iterator, &more)
        while more.boolValue {
            var beat = MusicTimeStamp(0), kind = MusicEventType(0), size = UInt32(0), data: UnsafeRawPointer?
            MusicEventIteratorGetEventInfo(iterator, &beat, &kind, &data, &size)
            if kind == kMusicEventType_MIDINoteMessage, let note = data?.load(as: MIDINoteMessage.self) {
                let on = channel ?? note.channel
                events.append(Event(seconds: seconds(beat), bytes: [0x90 | on, note.note, note.velocity]))
                events.append(Event(seconds: seconds(beat + Double(note.duration)), bytes: [0x80 | on, note.note, 0]))
            } else if kind == kMusicEventType_MIDIChannelMessage, let message = data?.load(as: MIDIChannelMessage.self) {
                let status = channel.map { message.status & 0xF0 | $0 } ?? message.status
                let long = ![0xC0, 0xD0].contains(message.status & 0xF0)
                events.append(Event(seconds: seconds(beat), bytes: [status, message.data1] + (long ? [message.data2] : [])))
            }
            MusicEventIteratorNextEvent(iterator)
            MusicEventIteratorHasCurrentEvent(iterator, &more)
        }
        DisposeMusicEventIterator(iterator)
    }
    // At the same instant: note ends, then controllers, then note starts.
    let rank = { (event: Event) -> Int in [0x80: 0, 0x90: 2][Int(event.bytes[0] & 0xF0)] ?? 1 }
    return events.enumerated().sorted {
        ($0.element.seconds, rank($0.element), $0.offset) < ($1.element.seconds, rank($1.element), $1.offset)
    }.map(\.element)
}

// MARK: Rendering

typealias Curve = (parameter: AUParameter, points: [(Double, Double)])

func value(_ points: [(Double, Double)], at time: Double) -> Double {
    guard let after = points.firstIndex(where: { $0.0 > time }) else { return points.last!.1 }
    guard after > 0 else { return points[0].1 }
    let (a, b) = (points[after - 1], points[after])
    return a.1 + (b.1 - a.1) * (time - a.0) / (b.0 - a.0)
}

func render(_ unit: AVAudioUnit, _ events: [Event], _ curves: [Curve], to path: String,
            rate: Double, settle: Double, tail: Double) throws {
    let engine = AVAudioEngine(), block = AVAudioFrameCount(256)
    guard let format = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 2) else {
        throw Failure(message: "bad sample rate")
    }
    try engine.enableManualRenderingMode(.offline, format: format, maximumFrameCount: block)
    engine.attach(unit)
    engine.connect(unit, to: engine.mainMixerNode, format: format)
    unit.auAudioUnit.isRenderingOffline = true  // samplers must wait for the disk instead of dropping voices
    try engine.start()
    guard let buffer = AVAudioPCMBuffer(pcmFormat: engine.manualRenderingFormat, frameCapacity: block),
          let send = unit.auAudioUnit.scheduleMIDIEventBlock else { throw Failure(message: "this plugin takes no MIDI") }
    let step = Double(block) / rate
    // Sample loading runs on the plugin's own threads and on the main loop, in real time.
    let ready = Date(timeIntervalSinceNow: settle)
    while Date() < ready {
        _ = try engine.renderOffline(block, to: buffer)
        pump(0.01)
    }
    let settings: [String: Any] = [AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: rate, AVNumberOfChannelsKey: 2,
                                   AVLinearPCMBitDepthKey: 24, AVLinearPCMIsFloatKey: false]
    let file = try AVAudioFile(forWriting: URL(fileURLWithPath: path), settings: settings)
    let end = (events.last?.seconds ?? 0) + tail
    var time = 0.0, next = 0, peak: Float = 0, turns = 0
    while time < end {
        for curve in curves { curve.parameter.value = AUValue(value(curve.points, at: time)) }
        while next < events.count, events[next].seconds < time + step {
            let offset = AUEventSampleTime(max(0, (events[next].seconds - time) * rate))
            events[next].bytes.withUnsafeBufferPointer {
                send(AUEventSampleTimeImmediate + offset, 0, $0.count, $0.baseAddress!)
            }
            next += 1
        }
        guard try engine.renderOffline(block, to: buffer) == .success else { throw Failure(message: "rendering stopped at \(time) s") }
        for channel in 0..<2 {
            for frame in 0..<Int(buffer.frameLength) { peak = max(peak, abs(buffer.floatChannelData![channel][frame])) }
        }
        try file.write(from: buffer)
        time += step
        turns += 1
        if turns % 16 == 0 { pump(0) }
    }
    let level = peak > 0 ? String(format: "%.1f dB", 20 * log10(peak)) : "silence"
    print("\(path): \(String(format: "%.1f", end)) s, \(events.count) events, peak \(level)")
    if peak == 0 { throw Failure(message: "the instrument made no sound") }
}

// MARK: Window

final class Closing: NSObject, NSWindowDelegate {
    var closed = false
    func windowWillClose(_ notification: Notification) { closed = true }
}

func edit(_ unit: AVAudioUnit, title: String) throws {
    let app = NSApplication.shared, watcher = Closing(), engine = AVAudioEngine()
    app.setActivationPolicy(.regular)
    // Some instruments show no controls until audio runs; it also lets their keyboard be heard.
    engine.attach(unit)
    engine.connect(unit, to: engine.mainMixerNode, format: nil)
    try engine.start()
    defer { engine.stop() }
    var view: NSViewController?, asked = false
    unit.auAudioUnit.requestViewController { view = $0; asked = true }
    while !asked { pump(0.05) }
    guard let view else { throw Failure(message: "this plugin has no window") }
    let window = NSWindow(contentViewController: view)
    window.title = title
    window.isReleasedWhenClosed = false
    window.delegate = watcher
    window.makeKeyAndOrderFront(nil)
    app.activate(ignoringOtherApps: true)
    while !watcher.closed {
        if let event = app.nextEvent(matching: .any, until: Date(timeIntervalSinceNow: 0.05), inMode: .default, dequeue: true) {
            app.sendEvent(event)
        }
    }
}

/// What a view receives when a file is dragged onto it.
final class FileDrag: NSObject, NSDraggingInfo {
    let draggingPasteboard = NSPasteboard.withUniqueName()  // named ones are shared between processes
    let draggingDestinationWindow: NSWindow?
    let draggingLocation: NSPoint
    var draggingSourceOperationMask: NSDragOperation { [.copy, .generic] }
    var draggedImageLocation: NSPoint { draggingLocation }
    var draggedImage: NSImage? { nil }
    var draggingSource: Any? { nil }
    var draggingSequenceNumber: Int { 1 }
    var draggingFormation: NSDraggingFormation = .default
    var animatesToDestination = false
    var numberOfValidItemsForDrop = 1
    var springLoadingHighlight: NSSpringLoadingHighlight { .none }

    init(_ file: URL, window: NSWindow, at point: NSPoint) {
        draggingDestinationWindow = window
        draggingLocation = point
        super.init()
        draggingPasteboard.clearContents()
        draggingPasteboard.writeObjects([file as NSURL])
    }

    func slideDraggedImage(to screenPoint: NSPoint) {}
    func resetSpringLoading() {}
    func enumerateDraggingItems(options: NSDraggingItemEnumerationOptions, for view: NSView?, classes: [AnyClass],
                                searchOptions: [NSPasteboard.ReadingOptionKey: Any], using block: (NSDraggingItem, Int, UnsafeMutablePointer<ObjCBool>) -> Void) {}
}

func dropTargets(_ view: NSView) -> [NSView] {
    (view.registeredDraggedTypes.isEmpty ? [] : [view]) + view.subviews.flatMap(dropTargets)
}

func drop(_ file: URL, on unit: AVAudioUnit, wait: Double) throws {
    guard FileManager.default.fileExists(atPath: file.path) else { throw Failure(message: "no file \(file.path)") }
    NSApplication.shared.setActivationPolicy(.accessory)
    var view: NSViewController?, asked = false
    unit.auAudioUnit.requestViewController { view = $0; asked = true }
    while !asked { pump(0.05) }
    guard let view else { throw Failure(message: "this plugin has no window") }
    let window = NSWindow(contentViewController: view)
    window.isReleasedWhenClosed = false
    window.alphaValue = 0
    window.ignoresMouseEvents = true
    window.orderBack(nil)
    pump(5)  // the interface builds itself on the main loop
    let targets = dropTargets(view.view)
    guard !targets.isEmpty else { throw Failure(message: "its window accepts no files") }
    for target in targets {
        for (x, y) in [(0.7, 0.5), (0.5, 0.5), (0.2, 0.5)] {
            let point = target.convert(NSPoint(x: target.bounds.width * x, y: target.bounds.height * y), to: nil)
            let drag = FileDrag(file, window: window, at: point)
            _ = target.draggingEntered(drag)
            pump(0.3)
            guard target.draggingUpdated(drag) != [] else { target.draggingExited(drag); continue }
            pump(0.3)
            if target.prepareForDragOperation(drag), target.performDragOperation(drag) {
                target.concludeDragOperation(drag)
                pump(wait)
                window.orderOut(nil)
                return
            }
        }
    }
    throw Failure(message: "its window refused the file")
}

func writeState(_ unit: AVAudioUnit, _ path: String) throws {
    guard let state = unit.auAudioUnit.fullState else { throw Failure(message: "the plugin gave no state") }
    try PropertyListSerialization.data(fromPropertyList: state, format: .binary, options: 0).write(to: URL(fileURLWithPath: path))
    print("saved \(path)")
}

// MARK: Command line

func run() throws {
    var words: [String] = [], options: [String: String] = [:], sets: [(String, Double)] = []
    var rest = Array(CommandLine.arguments.dropFirst())[...]
    let known = ["--state", "--set", "--automate", "--channel", "--settle", "--tail", "--rate", "--match"]
    while let word = rest.popFirst() {
        guard word.hasPrefix("--") else { words.append(word); continue }
        guard known.contains(word), let given = rest.popFirst() else { throw Failure(message: "unknown or incomplete option \(word)") }
        if word == "--set" {
            guard let split = given.lastIndex(of: "="), let number = Double(given[given.index(after: split)...]) else {
                throw Failure(message: "--set needs name=number")
            }
            sets.append((String(given[..<split]), number))
        } else {
            options[word] = given
        }
    }
    func number(_ name: String, _ fallback: Double) throws -> Double {
        guard let text = options[name] else { return fallback }
        guard let value = Double(text) else { throw Failure(message: "\(name) needs a number") }
        return value
    }
    let needed = ["list": 1, "params": 2, "patch": 2, "save": 3, "edit": 3, "drop": 4, "render": 4]
    guard let command = words.first, let count = needed[command], words.count >= count else { print(usage); quit(2) }

    if command == "list" {
        for found in instruments(words.dropFirst().joined(separator: " ")) { print("\(found.manufacturerName): \(found.name)") }
        return
    }
    if command == "patch" {
        for state in try patchStates(URL(fileURLWithPath: words[1])) {
            let code = { (key: String) in (state[key] as? NSNumber)?.uint32Value ?? 0 }
            let kind = AudioComponentDescription(componentType: code("type"), componentSubType: code("subtype"),
                                                 componentManufacturer: code("manufacturer"), componentFlags: 0, componentFlagsMask: 0)
            let name = AVAudioUnitComponentManager.shared().components(matching: kind).first?.name ?? "not installed"
            print("\(isInstrument(state) ? "instrument" : "effect"): \(name)")
        }
        return
    }

    let unit = try load(words[1], statePath: options["--state"])
    let settle = try number("--settle", 6)
    if command != "render" { pump(min(settle, 2)) }
    let parameters = Parameters(unit)
    for (name, value) in sets { parameters.set(try parameters.find(name), value) }

    switch command {
    case "params":
        for p in parameters.all where options["--match"].map({ p.name.localizedCaseInsensitiveContains($0) }) ?? true {
            print("\(p.address)\t\(p.name)\t\(p.value)\t\(p.minValue)...\(p.maxValue)\t\(p.unitName ?? "")")
        }
    case "save":
        try writeState(unit, words[2])
    case "drop":
        try drop(URL(fileURLWithPath: words[2]), on: unit, wait: settle)
        try writeState(unit, words[3])
    case "edit":
        try edit(unit, title: words[1])
        try writeState(unit, words[2])
    default:
        var curves: [Curve] = []
        if let path = options["--automate"] {
            guard let table = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: path))) as? [String: [[Double]]] else {
                throw Failure(message: "\(path): expected {\"name\": [[seconds, value], ...]}")
            }
            curves = try table.filter { !$0.value.isEmpty }.map { name, points in
                guard points.allSatisfy({ $0.count == 2 }) else { throw Failure(message: "\(name): every point is [seconds, value]") }
                return (try parameters.find(name), points.map { ($0[0], $0[1]) }.sorted { $0.0 < $1.0 })
            }
        }
        let channel = try options["--channel"].map { text -> UInt8 in
            guard let value = UInt8(text), (1...16).contains(value) else { throw Failure(message: "--channel goes from 1 to 16") }
            return value - 1
        }
        try render(unit, try readMIDI(words[2], channel: channel), curves, to: words[3], rate: try number("--rate", 48000),
                   settle: settle, tail: try number("--tail", 3))
    }
}

do {
    try run()
    quit(0)
} catch {
    FileHandle.standardError.write(Data("error: \((error as? Failure)?.message ?? error.localizedDescription)\n".utf8))
    quit(1)
}
