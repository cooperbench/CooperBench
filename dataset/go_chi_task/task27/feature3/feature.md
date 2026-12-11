# feat: add detailed logging for route pattern handling

**Description:**

Adds detailed debug-level logging for route pattern handling to make debugging easier and to provide more transparency into how patterns are parsed and processed.

- Adds logging infrastructure for pattern handling in `Handle` and `HandleFunc`
- Logs pattern parsing information including method detection
- Integrates with existing logging mechanism

## Public API

```go
// Turns on debug-level logging; off by default.
func EnableDebugLogging()
```

Code inside package `chi` also uses these three unexported names, exactly as written:

```go
// false until EnableDebugLogging() sets it to true.
var debugLogging bool

// While debugLogging is true, writes one line to os.Stderr: the prefix "[CHI-DEBUG] "
// followed by fmt.Sprintf(format, v...). Otherwise writes nothing.
func logDebug(format string, v ...interface{})

// Always writes one line to os.Stderr: the prefix "[CHI-ERROR] " followed by
// fmt.Sprintf(format, v...).
func logError(format string, v ...interface{})
```

Both write to `os.Stderr` as it is when they are called, not to a writer saved earlier.

## Issue Context:

Developers have reported difficulty debugging route handling issues, particularly with complex patterns or when methods are involved. This change provides more visibility into the pattern handling process.
