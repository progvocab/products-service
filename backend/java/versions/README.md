

### **JVM-internals table** 


| Java Version      | JVM Internal Features Added                          | JVM Enhancements / Tuning                          | JVM Features Deprecated / Removed                         |
| ----------------- | ---------------------------------------------------- | -------------------------------------------------- | --------------------------------------------------------- |
| **Java 8**        | Metaspace replaces PermGen                           | ParallelGC, CMS tuning                             | PermGen removed                                           |
| **Java 9**        | Modular JVM (Jigsaw), Compact Strings                | G1 becomes default GC                              | No major removals                                         |
| **Java 10**       | Unified GC Interface                                 | Application CDS (AOT-friendly)                     | No major removals                                         |
| **Java 11**       | Flight Recorder + JFR Event Streaming                | ZGC experimental release                           | Java EE/CORBA removal indirectly simplifies JVM modules   |
| **Java 12**       | Abortable Mixed Collections (G1), C1/C2 improvements | JVMTI improvements                                 | No major removals                                         |
| **Java 13**       | Dynamic CDS Archives                                 | Rewritten NIO Socket layer                         | Pack200 deprecated (affects class file toolchain)         |
| **Java 14**       | Enhanced NPE for diagnostics                         | G1 region pinning improvements                     | Solaris/SPARC Port removed                                |
| **Java 15**       | Hidden Classes for dynamic frameworks                | ZGC & Shenandoah improvements                      | Nashorn removed; RMI Activation deprecated                |
| **Java 16**       | Elastic Metaspace                                    | Vector API (incubator); CDS archiving              | Deprecated `Thread.stop()` removed                        |
| **Java 17 (LTS)** | Strong encapsulation of JDK internals                | New macOS Metal rendering pipeline                 | Applet API deprecated (JVM plugin stack effectively dead) |
| **Java 18**       | UTF-8 default across JVM runtime                     | JDK Flight Recorder tuning                         | Security Manager marked for removal                       |
| **Java 19**       | Virtual Threads runtime support (Loom)               | Enhanced Foreign Function & Memory internals       | No major removals                                         |
| **Java 20**       | Scoped Values (runtime primitive for Loom)           | Virtual Thread scheduler refinement                | Deprecation clean-up of old APIs                          |
| **Java 21 (LTS)** | Finalized Virtual Threads, new Thread Scheduler      | ZGC improvements; Region Pinning Removal           | Security Manager removed                                  |
| **Java 22**       | Structured Concurrency runtime                       | Vector API iteration, JIT tuning                   | Finalization scheduled for removal                        |
| **Java 23**       | Class-File API (replace ASM dependency patterns)     | G1/ZGC/OpenJ9 improvements; VThread runtime tuning | Finalization disabled by default                          |

### **Java language–syntax features table** 
 

| Java Version      | New Language Syntax Introduced                                       | Syntax Enhancements                             | Syntax Deprecated / Removed                                              |
| ----------------- | -------------------------------------------------------------------- | ----------------------------------------------- | ------------------------------------------------------------------------ |
| **Java 8**        | Lambda expressions `()->{}`, Method references `::`, Default methods | Functional interfaces inferred automatically    | No syntax removed                                                        |
| **Java 9**        | Module declarations (`module {}`)                                    | Private interface methods                       | No syntax removed                                                        |
| **Java 10**       | `var` for local variable type inference                              | Improved type inference for anonymous classes   | No syntax removed                                                        |
| **Java 11**       | `var` allowed in lambda parameters                                   | New string literal helpers (not syntax)         | No syntax removed                                                        |
| **Java 12**       | Switch Expressions (preview) → `switch(x) -> ...`                    | Arrow-based switch rules                        | No syntax removed                                                        |
| **Java 13**       | Text blocks `""" ... """` (preview)                                  | Escape sequences improved                       | No syntax removed                                                        |
| **Java 14**       | Records (preview) `record Point(int x, int y)`                       | Pattern matching for `instanceof` (preview)     | No syntax removed                                                        |
| **Java 15**       | Sealed classes (preview) `permits`                                   | Text blocks become standard                     | No syntax removed                                                        |
| **Java 16**       | Records (standard)                                                   | Pattern Matching (standard)                     | No syntax removed                                                        |
| **Java 17 (LTS)** | Sealed classes (standard)                                            | Switch pattern matching preview                 | Applet syntax irrelevant → effectively dead                              |
| **Java 18**       | No new syntax                                                        | UTF-8 default — not syntax                      | No syntax removed                                                        |
| **Java 19**       | Record Patterns (preview), `case Point(int x, int y)`                | Switch with pattern matching updated            | No syntax removed                                                        |
| **Java 20**       | Record Patterns (2nd preview)                                        | Pattern matching refinements                    | No syntax removed                                                        |
| **Java 21 (LTS)** | Unnamed Classes & Instance Main (preview)                            | Pattern Matching (standard), Switch refinements | Security Manager related syntax deprecated earlier (not language syntax) |
| **Java 22**       | No new syntax                                                        | Stream-like pattern updates (not syntax)        | No syntax removed                                                        |
| **Java 23**       | No new major syntax                                                  | Class-File API (not language syntax)            | Finalization removed → affects old finalize() usage but not syntax       |

**JIT/C2/C1 improvements**

 | Java Version | JIT / C1 / C2 Improvements                                                                                                                                                                                             |
| ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Java 8**   | **C2:** Major improvements to escape analysis, inlining, loop optimizations. **C1:** Better profiling and tiered compilation. **JIT:** Improved tiered compilation (`C1 → C2`) became the common server-mode strategy. |
| **Java 9**   | **JIT:** Improved intrinsic support and compiler optimizations. **C2:** Better loop optimizations and escape analysis. **C1:** Improved compilation performance.                                                       |
| **Java 10**  | **C2:** Improvements to loop optimizations and compiler performance. **JIT:** Better handling of profiling information.                                                                                                |
| **Java 11**  | **C2:** Improved vectorization, loop optimizations and intrinsic implementations. **C1:** Faster compilation. **JIT:** Better startup/throughput balance.                                                              |
| **Java 12**  | **C2:** Further improvements to escape analysis and loop optimizations. **JIT:** Better compiler performance and profiling.                                                                                            |
| **Java 13**  | **C2:** Improvements in loop optimizations and vectorization. **JIT:** Better compilation efficiency.                                                                                                                  |
| **Java 14**  | **C2:** Improved escape analysis and scalar replacement. **JIT:** Better inlining and intrinsic optimizations.                                                                                                         |
| **Java 15**  | **C2:** Continued improvements to escape analysis, vectorization and intrinsic handling. **C1:** Compilation improvements.                                                                                             |
| **Java 16**  | **C2:** Significant compiler improvements, including better vectorization. **JIT:** Better support for new platform features.                                                                                          |
| **Java 17**  | **C2:** Continued improvements in loop optimizations, vectorization and intrinsics. **JIT:** Better compilation and profiling. **C1:** Various compiler performance improvements.                                      |
| **Java 18**  | **C2:** Improvements to vectorization and compiler optimizations. **JIT:** Better compilation performance.                                                                                                             |
| **Java 19**  | **C2:** Improvements supporting modern CPU instructions and vector operations. **JIT:** Continued optimization of compilation and profiling.                                                                           |
| **Java 20**  | **C2:** Improvements to vectorization, escape analysis and loop optimizations. **JIT:** Compiler refinements.                                                                                                          |
| **Java 21**  | **C2:** Further vectorization and optimization improvements. **JIT:** Better performance for modern Java language/runtime features. **C1:** Compilation refinements.                                                   |
| **Java 22**  | **C2:** Continued improvements in vectorization, loop optimizations and intrinsics. **JIT:** Better optimization of modern Java constructs.                                                                            |
| **Java 23**  | **C2:** Ongoing improvements in vectorization, inlining and escape analysis. **JIT:** Compiler performance and optimization refinements.                                                                               |
| **Java 24**  | **C2:** Continued optimization and vectorization improvements. **JIT:** Better compilation and runtime optimization.                                                                                                   |
| **Java 25**  | **C2:** Continued work on optimization, vectorization, escape analysis and compiler performance. **JIT:** Ongoing improvements to compilation and runtime performance.                                                 |

**takeaway:**
`C1 = fast compilation + moderate optimization` → `C2 = slower compilation + aggressive optimization` → **Tiered Compilation = C1 first, then C2 using runtime profiling information.**




More:

* A **Mermaid timeline of JVM evolution**
* A **separate table only for GC evolution across versions**

 
* A separate table **only for pattern matching–related features**
* A **syntax-only cheat sheet** with examples


