# Release notes

## 0.4.0

### 中文

- 首页、工具栏和项目面板统一使用 **新建任务**。同一个窗口支持单独保存当前文件、整套导出、创建项目任务和本地运行。
- 任务名按计算类型与结构自动填写。手动修改后保留，支持中文名称。创建前可以查看预计目录。
- 启动时先显示加载页。优化了亮暗主题、高分屏图标、晶胞边框、编辑工具和小窗口布局。
- 首页显示后预加载常用文件读取模块。项目树按需读取任务，原子表按需显示单元格。批量处理成键和三维几何，减少大结构打开与旋转时的等待。
- 运行前检查必要输入和实际 MPI 配置。运行中显示用时、进程号和输出。修复了切换项目后的状态回写、重复启动保护和文件写入失败时的恢复。
- Windows 包含中英文离线图文手册。在 **帮助 → 用户手册** 打开。

**更新提示**　先结束正在执行的计算，关闭旧版，再完整解压新包。已有项目可以继续打开。重新提交同一任务可能覆盖旧结果，请先备份。

### English

- **New Calculation** is available on the welcome page, toolbar and Project panel. Use the same inputs to save one file, export a set, create a run or launch it locally.
- Run names follow the structure and calculation type until edited. The directory preview supports non-Latin names.
- Startup now shows a loading window. Updated both themes, high-DPI icons, unit-cell contrast, editing controls and small-window layouts.
- Common readers warm up after startup. Project files and atom-table cells load on demand. Batched bond geometry and instanced drawing speed up larger structures.
- The launch review checks inputs and the actual MPI configuration. The monitor shows elapsed time, PID and output. Fixes cover cross-project status updates, duplicate launches and failed input writes.
- The Windows package includes illustrated offline manuals in both languages under **Help → User Guide**.

**Upgrading** — Finish active calculations and close the older version before unpacking the new folder. Existing projects can still be opened. Back up earlier results before rerunning a calculation.

### Execution notes

Jobs are managed by the process that launched them. Keep it open for exit-status updates. VASPen reports process completion and does not determine scientific convergence. The package excludes VASP and the POTCAR library.
