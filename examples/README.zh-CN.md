# VASPen 离线示例库

[English](README.md) · [中文用户手册](../docs/user-guide-zh.md)

从首页或 **文件 → 示例库** 打开。20 个练习分成 6 组，包含 17 个单独结构和 3 对 NEB 端点，一共 23 个结构文件。预览和练习无需联网，也无需配置 VASP。

**第一次使用** 可以选“快速入门”的金刚石，点 **打开示例**，在工作区测量最近邻 C–C 距离，结果应约为 1.54 Å。再点 **新建任务**，查看 SCF 的四个输入页签。请把副本和项目保存在示例目录之外。

## 1. 快速入门

| 结构 | 化学式 | 位点 | 练习 |
| --- | --- | ---: | --- |
| [金刚石](01-basics/C_diamond.vasp) | C | 8 | 旋转晶胞，测量一对近邻 C–C 距离，再创建首个 SCF 任务。 |
| [金刚石型硅](01-basics/Si_diamond.vasp) | Si | 8 | 对比硅与金刚石的晶格参数，练习从惯用胞转为原胞。 |
| [岩盐型氯化钠](01-basics/NaCl_rocksalt.vasp) | NaCl | 8 | 查看两种元素的配位，核对 POSCAR 与 POTCAR 的元素顺序。 |

## 2. 块体晶体

| 结构 | 化学式 | 位点 | 练习 |
| --- | --- | ---: | --- |
| [面心立方铜 · 原胞](02-bulk/Cu_bulk_primitive.vasp) | Cu | 1 | 仅含 1 个 Cu 原子。试用 2 × 2 × 2 显示，再用对称性工具转换为惯用胞。 |
| [体心立方铁 · 超胞](02-bulk/Fe_bcc_2x2x2.vasp) | Fe | 16 | 选中原子并修改初始磁矩，检查 INCAR 中的 ISPIN 和 MAGMOM。 |
| [六方密排镁](02-bulk/Mg_hcp.vasp) | Mg | 2 | 查看非直角晶胞，切换分数坐标与笛卡尔坐标。 |
| [闪锌矿型砷化镓](02-bulk/GaAs_zincblende.vasp) | GaAs | 8 | 选择能带计算，检查自动建议的高对称点路径。 |
| [纤锌矿型氧化锌](02-bulk/ZnO_wurtzite.vasp) | ZnO | 4 | 在 KPOINTS 中调整间距，观察六方晶胞三个方向的网格数。 |
| [金红石型二氧化钛](02-bulk/TiO2_rutile.vasp) | TiO2 | 6 | 用查找对称性检查四方晶系。比较同一化学式的不同晶体结构。 |
| [钙钛矿型钛酸钡](02-bulk/BaTiO3_perovskite.vasp) | BaTiO3 | 5 | 查看 Ti–O 配位，练习生成 (001) 表面并比较终止面。 |

## 3. 表面与二维材料

| 结构 | 化学式 | 位点 | 练习 |
| --- | --- | ---: | --- |
| [铜 (111) 表面](03-surfaces/Cu_111_slab.vasp) | Cu | 36 | 将真空总厚度改为 15 Å，核对仍有 36 个原子。切换晶面时，从[配套铜块体](02-bulk/Cu_bulk_primitive.vasp)的惯用胞重新解理。 |
| [石墨烯 · 3 × 3](03-surfaces/graphene_3x3.xyz) | C | 18 | 检查二维周期边界。扩展 XYZ 文件中的晶格和周期方向会一并读取。 |
| [单层二硫化钼](03-surfaces/MoS2_monolayer.vasp) | MoS2 | 3 | 旋转到侧面检查 S–Mo–S 三层排列。c 轴包含真空。 |

## 4. 分子

| 结构 | 化学式 | 位点 | 练习 |
| --- | --- | ---: | --- |
| [二氧化碳分子](04-molecules/CO2.xyz) | CO2 | 3 | 测量 O–C–O 键角，再将分子包裹为周期晶胞。 |
| [苯分子](04-molecules/benzene.xyz) | C6H6 | 12 | 观察芳环并练习键级编辑。保存为 POSCAR 前需设置真空。 |

## 5. 无序结构与大晶胞

| 结构 | 化学式 | 位点 | 练习 |
| --- | --- | ---: | --- |
| [锆钛酸铅 · 部分占位](05-advanced/PZT_disordered.cif) | Pb(Zr,Ti)O3 | 5 | 查看混合占位的组分。POSCAR 无法完整保存部分占位，请保留原 CIF。 |
| [MFI 型全硅分子筛](05-advanced/MFI_zeolite.vasp) | SiO2 | 288 | 用空间填充或线框观察孔道，练习检查大晶胞。 |

## 6. NEB 路径

切换 **初态** 和 **末态** 检查配对，点 **准备 NEB…** 同时载入两端。下表的位点数指每个端点。插值只生成起始路径，能垒和过渡态需要后续计算验证。

| 结构 | 化学式 | 位点 | 练习 |
| --- | --- | ---: | --- |
| [乙烷甲基转动](06-neb/ethane_rotation/README.md) · [初态](06-neb/ethane_rotation/initial/POSCAR) · [末态](06-neb/ethane_rotation/final/POSCAR) | C2H6 | 8 | 各插入 5 个中间镜像，对比线性与 IDPP 插值在第 03 帧的 C–H 和 H–H 距离。 |
| [金 (111) 表面空位跳跃](06-neb/au111_vacancy_hop/README.md) · [初态](06-neb/au111_vacancy_hop/initial/POSCAR) · [末态](06-neb/au111_vacancy_hop/final/POSCAR) | Au | 35 | 核对两端的原子顺序和冻结层，检查每帧的选择性动力学标志。 |
| [含磷吸附基团迁移](06-neb/adsorbate_migration/README.md) · [初态](06-neb/adsorbate_migration/initial/POSCAR) · [末态](06-neb/adsorbate_migration/final/POSCAR) | C16HOP | 19 | 比较吸附位点。插值后检查迁移路径是否穿过基底。 |

## 数据说明

金刚石型硅、单层二硫化钼和二氧化碳采用手工构建的理想几何。其余文件沿用项目原有公开示例，PZT 的 CIF 保留了原始文件头。位点数按原文件统计，预览时重复晶胞不会改变导入结构。正式计算前请自行检查晶格、占位、真空和参数收敛性。

[示例目录清单](catalog.json) 只列出随程序发布的练习。Materials Project 查询有独立入口，保存的材料不会自动加入示例库。
