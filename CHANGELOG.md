# Release notes

## 0.5.2

### 中文

- 放大了 Windows 文件列表、桌面、任务栏和标题栏里的 VASPen 图案。16–40 像素使用简化矢量画稿，突出钢笔笔尖和金色原子。大图保留原画的晶格细节。
- 主程序和 MCP 可执行文件都包含 24 档图标，覆盖常用显示缩放比例。同步调整了启动页和首页的图标间距。

### English

- The VASPen mark now fills more of the available space in Explorer, desktop shortcuts, the taskbar and window titles. A compact vector design keeps the nib and gold atom visible at 16–40 px. Larger sizes retain the original lattice detail.
- Both Windows executables carry 24 icon sizes. The splash screen and welcome page have updated logo spacing.

## 0.5.1

### 中文

- 最近文件、项目和已登记结构不可用时以浅色显示。记录会保留，文件恢复后可以重新打开。
- 将晶格、超胞、对称性和表面工具归入 **结构** 菜单。支持沿周期方向将越界原子移回晶胞。分子真空盒可预览正交、立方和自定尺寸。
- 薄膜真空按表面法线测量，可调整所在面并接回跨边界的层。保留原子顺序、手动键、部分占位、冻结标志和磁矩。
- 修正带真空的薄膜换面时重复堆叠空隙，以及面内基矢变换导致的堆垛偏移。Cu(111) 示例已关联原始块体。外部薄膜可另选参考块体。重新解理不会复制旧表面上的吸附物或局部修改。

### English

- Unavailable files and projects stay visible as dimmed entries and can be reopened once restored.
- The **Structure** menu groups cell, symmetry and surface operations. Wrap atoms along periodic axes or preview an orthorhombic, cubic or custom molecule box.
- Slab re-boxing sets the total perpendicular gap and joins split layers. It retains site order, manual bonds, occupancies, constraints and magnetic moments.
- Re-cutting a film now uses a parent bulk instead of repeating vacuum. The Cu(111) example declares its parent. External films can use a separate bulk file. Corrected a lateral stacking error when reducing the surface basis.

## 0.5.0

### 中文

- **示例库** 独立提供六组共 20 个离线练习。支持按名称、化学式或文件名筛选，预览晶体和分子，一次载入 NEB 初末态。原有示例已移入分类子目录，旧的最近文件条目若失效，请从示例库重新打开。
- **Materials Project** 可按编号和化学式免密查找结构。预览显示三维模型、晶胞参数、空间群和按方法列出的热力学数据。可直接导入或保存 CIF 再打开。带隙等额外数据可选用个人 API 密钥。
- 窗口按需加载，查询可取消，翻页失败时保留当前预览。项目仍使用第 1 版 JSON，改进了路径校验和写入失败时的恢复。密钥不存入项目和设置，也不传给本地计算进程。
- 修正倾斜晶胞的晶面间距计算。按层数或目标厚度切割表面时，晶胞整体旋转不再改变间距。两个同名 NEB 端点复制进项目后均可重新打开。
- 中英文手册各新增两张配图。发布包仅从已提交的示例目录清单中选取结构与练习说明。

### English

- The offline **Example Library** groups 20 exercises into six sections. Search, preview and open individual structures or prepare both NEB endpoints. Reopen older recent-file entries from the library if their paths have changed.
- **Materials Project** supports public searches by formula or ID, 3D previews, lattice and symmetry details, thermodynamic data by method, direct import and CIF export. An optional personal key enables additional MP Summary properties.
- Dialogs load on demand. Searches are cancellable and failed page requests retain the last preview. Project JSON stays on schema 1 with stricter path validation and atomic writes. VASPen keeps MP credentials out of settings, projects and local calculation processes.
- Interplanar spacing for slab generation is now invariant under cell rotation, including for oblique cells. Two NEB endpoints originally named POSCAR both reopen after being copied into a project.
- Updated both illustrated manuals and restricted packaged examples to committed catalog entries and their guides.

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
