# Client protocol boundary

The client uses a memory-only bearer and versioned mutations. It never retries a save. A status read can refresh displayed values but cannot serve as a mutation receipt. A failed save-specific confirmation disables automatic reload for the loaded document without blocking a later explicit save. The server and real browser integration remain open.
