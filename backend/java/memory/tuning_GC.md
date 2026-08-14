| Step                            | What to tune                                                                                                                        |
| ------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **1. Choose GC**                | **G1** → balanced, **ZGC** → low latency, **Parallel GC** → throughput.                                                             |
| **2. Heap size**                | Set `-Xms` and `-Xmx` based on workload and available RAM.                                                                          |
| **3. GC target**                | For G1, use `-XX:MaxGCPauseMillis=200` as a starting target.                                                                        |
| **4. Allocation rate**          | Monitor object allocation rate and ensure enough heap headroom.                                                                     |
| **5. GC threads**               | Usually leave defaults; JVM ergonomics generally chooses appropriate values.                                                        |
| **6. GC logs**                  | Enable `-Xlog:gc*,safepoint` to identify pauses, frequency, and causes.                                                             |
| **7. Monitor**                  | Use **JFR**, GC logs, heap usage, CPU, allocation rate, and pause times.                                                            |
| **8. Adjust based on symptoms** | Frequent GC → increase heap/reduce allocation; long pauses → tune collector/heap; high GC CPU → investigate allocation/GC pressure. |
| **9. Avoid premature tuning**   | Change one parameter at a time and benchmark under realistic load.                                                                  |
