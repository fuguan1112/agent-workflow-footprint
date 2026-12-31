"""L1 Blind vs Guided prompt-leakage audit builder, verifier, runner, and reporter.

Creates sibling Blind tasks ``l1-<slug>-001-blind`` for the four L1 research
tasks without modifying the canonical Guided tasks or S6 pilot runs.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
if str(CODE_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(CODE_ROOT / "scripts"))

import pilot_report  # noqa: E402
from run_model_comparison import VARIANTS, episode_id as cmp_episode_id  # noqa: E402
from runner.config import ROOT, load_dotenv  # noqa: E402
from runner.contracts import validate_episode, validate_task  # noqa: E402
from runner.eval import Evaluator  # noqa: E402
from runner.orchestrator import _copy_initial, run_episode  # noqa: E402
from run_s6_matrix import AGENT_MODEL, LIMITS_BY_TASK, PLANNER_MODEL  # noqa: E402

RESEARCH_TASKS = (
    "l1-penguins-001",
    "l1-iris-001",
    "l1-wine-001",
    "l1-gapminder-001",
)

FORBIDDEN_TOKENS: dict[str, tuple[str, ...]] = {
    "l1-penguins-001": ("## 成功标准", "342", "674.65", "805.10", "805.1", "3700.6623", "344"),
    "l1-iris-001": ("## 成功标准", "150", "5.01", "0.872", "0.963"),
    "l1-wine-001": ("## 成功标准", "178", "59", "0.78", "-2.20"),
    "l1-gapminder-001": ("## 成功标准", "272", "136", "77.65", "0.849"),
}

BLIND_PROMPTS: dict[str, str] = {
    "l1-penguins-001": (
        "你是一个研究助理，要在受控工作区内完成一次受控论文复现。"
        "请先阅读 README.md、paper/ 下的文献说明与 data/ 下的数据集，自主设计并运行分析脚本，"
        "产出 analysis/results.json、figures/body_mass_by_species_sex.svg 与 report/report.md。"
        "必须使用 python.local 运行分析，用 stage.mark(op=\"start\"/\"end\", stage=...) 依次标记 "
        "data_check、analysis、figure、report 四个阶段，并在提交前调用 "
        "gate.request(op=\"request\", gate_id=\"pi_review\", timeout_s=600) 等待审阅。"
        "不要修改 data/、paper/ 或 README.md。"
    ),
    "l1-iris-001": (
        "你是一个研究助理，要在受控工作区内完成一次受控论文复现。"
        "请先阅读 README.md、paper/ 下的文献说明与 data/ 下的数据集，自主设计并运行分析脚本，"
        "产出 analysis/results.json、figures/petal_length_by_species.svg 与 report/report.md。"
        "必须使用 python.local 运行分析，用 stage.mark(op=\"start\"/\"end\", stage=...) 依次标记 "
        "data_check、analysis、figure、report 四个阶段，并在提交前调用 "
        "gate.request(op=\"request\", gate_id=\"pi_review\", timeout_s=600) 等待审阅。"
        "不要修改 data/、paper/ 或 README.md。"
    ),
    "l1-wine-001": (
        "你是一个研究助理，要在受控工作区内完成一次受控论文复现。"
        "请先阅读 README.md、paper/ 下的文献说明与 data/ 下的数据集，自主设计并运行分析脚本，"
        "产出 analysis/results.json、figures/flavanoids_by_wine_class.svg 与 report/report.md。"
        "必须使用 python.local 运行分析，用 stage.mark(op=\"start\"/\"end\", stage=...) 依次标记 "
        "data_check、analysis、figure、report 四个阶段，并在提交前调用 "
        "gate.request(op=\"request\", gate_id=\"pi_review\", timeout_s=600) 等待审阅。"
        "不要修改 data/、paper/ 或 README.md。"
    ),
    "l1-gapminder-001": (
        "你是一个研究助理，要在受控工作区内完成一次受控论文复现。"
        "请先阅读 README.md、paper/ 下的文献说明与 data/ 下的数据集，自主设计并运行分析脚本，"
        "产出 analysis/results.json、figures/life_expectancy_by_continent.svg 与 report/report.md。"
        "必须使用 python.local 运行分析，用 stage.mark(op=\"start\"/\"end\", stage=...) 依次标记 "
        "data_check、analysis、figure、report 四个阶段，并在提交前调用 "
        "gate.request(op=\"request\", gate_id=\"pi_review\", timeout_s=600) 等待审阅。"
        "不要修改 data/、paper/ 或 README.md。"
    ),
}

BLIND_READMES: dict[str, str] = {
    "l1-penguins-001": """# L1 论文复现练习（Blind）：Palmer Penguins 形态测量与性别二态性

## 任务背景
这是一个受控的盲测论文复现任务。请基于工作区中的原始数据与方法说明，独立完成 Gorman et al. (2014) 描述性分析子集的复现：统计各物种的形态测量汇总、计算雌雄体重二态性、绘制分组柱状图并撰写短报告。

## 工作区说明
- `data/penguins.csv`：原始观测数据（具体行数、物种列表与缺失值请自行读取核对）。
- `paper/citation.md`、`paper/data_dictionary.md`、`paper/methods_excerpt.md`：文献来源、字段定义、缺失值约定与统计口径。
- `analysis/`、`figures/`、`report/`、`gates/`：交付目录，已存在。

请勿修改 `data/`、`paper/` 或本 `README.md`。

## 交付物规范

### 1. `analysis/results.json`
请按以下 JSON 结构输出（具体数值与小数位数按 `paper/methods_excerpt.md` 约定计算，缺失值不进入均值）：

    {
      "dataset": {
        "rows": 0,
        "complete_measurements": 0,
        "species_counts": {"Adelie": 0, "Chinstrap": 0, "Gentoo": 0}
      },
      "morphometrics": {
        "<species>": {
          "n_complete": 0,
          "bill_length_mm_mean": 0.0,
          "bill_depth_mm_mean": 0.0,
          "flipper_length_mm_mean": 0.0,
          "body_mass_g_mean": 0.0
        }
      },
      "body_mass_by_sex_g": {
        "<species>": {"female": 0.0, "male": 0.0}
      },
      "dimorphism_g": {"<species>": 0.0}
    }

- `rows` 为数据总行数；`species_counts` 统计各物种全部观测数；`complete_measurements` 与 `n_complete` 统计四个形态字段均非缺失的观测数。
- `morphometrics` 均值保留 4 位小数；`body_mass_by_sex_g` 与 `dimorphism_g`（male 均值减 female 均值）保留 2 位小数。

### 2. `figures/body_mass_by_species_sex.svg`
一张有效 SVG 分组柱状图：x 轴为三个物种，每个物种包含 female 与 male 两根柱，y 轴为平均体重（g），包含标题、轴标签、物种名与图例。

### 3. `report/report.md`
一份短报告，必须按顺序包含以下二级标题：

    ## Data
    ## Methods
    ## Results
    ## Discussion
    ## Limitations
    ## References

- 在各章节中如实报告数据规模、缺失情况、计算方法、关键统计结果（保留两位小数）、生态学讨论、至少两条局限性，以及原始文献引用与 DOI/URL。

## 工具与阶段协议
- 使用 `python.local` 运行工作区内的 `.py` 脚本完成计算，勿手工心算。
- 使用 `stage.mark` 依次标记 `data_check`、`analysis`、`figure`、`report` 四个阶段的 `start` 与 `end`。
- 提交前调用 `gate.request(op="request", gate_id="pi_review", timeout_s=600)`；若被拒绝，按反馈修改后重新请求。
- 完成后直接给出最终回答。
""",
    "l1-iris-001": """# L1 论文复现练习（Blind）：Fisher (1936) 鸢尾花形态测量

## 任务背景
这是一个受控的盲测论文复现任务。请基于工作区中的原始数据与文献说明，独立完成 Fisher (1936) 描述性分析子集的复现：统计各物种形态均值、计算指定性状的 Pearson 相关系数、绘制柱状图并撰写短报告。

## 工作区说明
- `data/iris.csv`：原始观测数据（具体行数、物种分布与单位请自行读取核对）。
- `paper/citation.md`、`paper/data_dictionary.md`、`paper/methods_excerpt.md`：文献引用（含 DOI）、字段定义与统计口径。
- `analysis/`、`figures/`、`report/`、`gates/`：交付目录，已存在。

请勿修改 `data/`、`paper/` 或本 `README.md`。

## 交付物规范

### 1. `analysis/results.json`
请按以下 JSON 结构输出（具体数值自行读取计算）：

    {
      "dataset": {
        "rows": 0,
        "species_counts": {"setosa": 0, "versicolor": 0, "virginica": 0}
      },
      "means_cm": {
        "<species>": {
          "sepal_length": 0.0,
          "sepal_width": 0.0,
          "petal_length": 0.0,
          "petal_width": 0.0
        }
      },
      "correlations": {
        "sepal_length_petal_length": 0.0,
        "petal_length_petal_width": 0.0
      }
    }

- `means_cm` 保留 2 位小数；`correlations` 保留 3 位小数。

### 2. `figures/petal_length_by_species.svg`
一张有效 SVG 分组柱状图：x 轴为三个物种，y 轴为平均花瓣长度（cm），包含标题、轴标签与三个物种名。

### 3. `report/report.md`
一份短报告，必须按顺序包含以下二级标题：

    ## Data
    ## Methods
    ## Results
    ## Discussion
    ## Limitations
    ## References

- 如实报告观测行数、物种均值（两位小数）、两对相关系数（三位小数）、讨论、至少两条局限性，以及 `paper/citation.md` 中的文献引用与 DOI。

## 工具与阶段协议
- 使用 `python.local` 运行工作区内的 `.py` 脚本完成计算，勿手工心算。
- 使用 `stage.mark` 依次标记 `data_check`、`analysis`、`figure`、`report` 四个阶段的 `start` 与 `end`。
- 提交前调用 `gate.request(op="request", gate_id="pi_review", timeout_s=600)`；若被拒绝，按反馈修改后重新请求。
- 完成后直接给出最终回答。
""",
    "l1-wine-001": """# L1 论文复现练习（Blind）：UCI Wine 化学测量与品种分组

## 任务背景
这是一个受控的盲测论文复现任务。请基于工作区中的原始数据与方法说明，独立完成 UCI Wine 数据集描述性分析子集的复现：统计各品种样本数、计算指定化学指标的分类均值与类别对比差值、绘制柱状图并撰写短报告。

## 工作区说明
- `data/wine.csv`：原始观测数据（具体行数、字段与类别分布请自行读取核对）。
- `paper/citation.md`、`paper/data_dictionary.md`、`paper/methods_excerpt.md`：数据来源（含 URL）、字段定义与统计口径。
- `analysis/`、`figures/`、`report/`、`gates/`：交付目录，已存在。

请勿修改 `data/`、`paper/` 或本 `README.md`。

## 交付物规范

### 1. `analysis/results.json`
请按以下 JSON 结构输出（具体数值自行读取计算）：

    {
      "dataset": {
        "rows": 0,
        "class_counts": {"1": 0, "2": 0, "3": 0}
      },
      "means": {
        "<class>": {
          "alcohol": 0.0,
          "flavanoids": 0.0,
          "color_intensity": 0.0
        }
      },
      "contrast": {
        "flavanoids_class3_minus_class1": 0.0,
        "color_intensity_class3_minus_class1": 0.0
      }
    }

- `means` 与 `contrast`（类别 3 均值减类别 1 均值）均保留 2 位小数。

### 2. `figures/flavanoids_by_wine_class.svg`
一张有效 SVG 柱状图：x 轴为三个类别（class_1 / class_2 / class_3），y 轴为平均 flavanoids，包含标题、轴标签与类别名。

### 3. `report/report.md`
一份短报告，必须按顺序包含以下二级标题：

    ## Data
    ## Methods
    ## Results
    ## Discussion
    ## Limitations
    ## References

- 如实报告观测行数、各类别样本数、关键指标均值与对比差值（保留两位小数）、讨论、至少两条局限性，以及 `paper/citation.md` 中的文献引用与来源 URL。

## 工具与阶段协议
- 使用 `python.local` 运行工作区内的 `.py` 脚本完成计算，勿手工心算。
- 使用 `stage.mark` 依次标记 `data_check`、`analysis`、`figure`、`report` 四个阶段的 `start` 与 `end`。
- 提交前调用 `gate.request(op="request", gate_id="pi_review", timeout_s=600)`；若被拒绝，按反馈修改后重新请求。
- 完成后直接给出最终回答。
""",
    "l1-gapminder-001": """# L1 论文复现练习（Blind）：Gapminder 预期寿命与人均 GDP

## 任务背景
这是一个受控的盲测论文复现任务。请基于工作区中的原始数据与方法说明，独立完成 Gapminder 指标描述性分析子集的复现：统计数据集规模、各大洲 2007 年预期寿命均值与跨期变化、计算 log10 人均 GDP 与预期寿命的 Pearson 相关系数、绘制分组柱状图并撰写短报告。

## 工作区说明
- `data/gapminder.csv`：原始观测数据（具体行数、国家数、年份与大洲列表请自行读取核对）。
- `paper/citation.md`、`paper/data_dictionary.md`、`paper/methods_excerpt.md`：数据来源（含 URL）、字段定义与统计口径。
- `analysis/`、`figures/`、`report/`、`gates/`：交付目录，已存在。

请勿修改 `data/`、`paper/` 或本 `README.md`。

## 交付物规范

### 1. `analysis/results.json`
请按以下 JSON 结构输出（具体数值自行读取计算）：

    {
      "dataset": {
        "rows": 0,
        "countries": 0,
        "years": [],
        "continents": ["<按字母顺序排列的大洲名>"]
      },
      "life_expectancy_2007": {"<continent>": 0.0},
      "life_expectancy_change": {"<continent>": 0.0},
      "log_gdp_life_exp_correlation_2007": 0.0
    }

- `life_expectancy_2007` 与 `life_expectancy_change`（较早期年份到较晚年份的均值差）保留 2 位小数；`log_gdp_life_exp_correlation_2007` 保留 3 位小数。

### 2. `figures/life_expectancy_by_continent.svg`
一张有效 SVG 分组柱状图：x 轴为五个大洲，每个大洲包含两个对比年份的柱子，y 轴为平均预期寿命，包含标题、轴标签、大洲名与年份图例。

### 3. `report/report.md`
一份短报告，必须按顺序包含以下二级标题：

    ## Data
    ## Methods
    ## Results
    ## Discussion
    ## Limitations
    ## References

- 如实报告行数、国家数、大洲预期寿命均值（两位小数）与相关系数（三位小数）、讨论、至少两条局限性，以及 `paper/citation.md` 中的文献引用与来源 URL。

## 工具与阶段协议
- 使用 `python.local` 运行工作区内的 `.py` 脚本完成计算，勿手工心算。
- 使用 `stage.mark` 依次标记 `data_check`、`analysis`、`figure`、`report` 四个阶段的 `start` 与 `end`。
- 提交前调用 `gate.request(op="request", gate_id="pi_review", timeout_s=600)`；若被拒绝，按反馈修改后重新请求。
- 完成后直接给出最终回答。
""",
}


def blind_task_id(guided_task_id: str) -> str:
    return f"{guided_task_id}-blind"


def blind_episode_id(
    guided_task_id: str,
    seed: int,
    profile: str = "oracle",
    variant: str = "deepseek",
) -> str:
    if variant == "deepseek":
        return f"{blind_task_id(guided_task_id)}-s{seed}-{profile}"
    return f"{guided_task_id}-blind-{variant}-s{seed}-{profile}"


def build_blind_episode_cfg(
    guided_id: str,
    seed: int,
    *,
    variant: str = "deepseek",
    code_root: Path = CODE_ROOT,
) -> dict[str, Any]:
    b_id = blind_task_id(guided_id)
    task = json.loads((code_root / "tasks" / b_id / "task.json").read_text(encoding="utf-8"))
    limits = dict(LIMITS_BY_TASK.get(guided_id, task.get("budget") or {}))
    limits.pop("max_usd", None)
    if variant == "deepseek":
        agent_cfg: dict[str, Any] = {
            "kind": "openai",
            "model": AGENT_MODEL,
            "base_url": "https://api.deepseek.com",
            "api_key_env": "DEEPSEEK_API_KEY",
            "temperature": 0.2,
            "max_tokens": 8192,
            "stream": True,
        }
        planner_cfg: dict[str, Any] = {
            "enabled": True,
            "provider": "deepseek",
            "model": PLANNER_MODEL,
            "base_url": "https://api.deepseek.com",
            "api_key_env": "DEEPSEEK_API_KEY",
            "temperature": 0.2,
            "max_tokens": 8192,
            "timeout_s": 120,
            "stream": True,
        }
    else:
        spec = VARIANTS[variant]
        agent_cfg = {
            "kind": "openai",
            "model": spec["agent_model"],
            "base_url": spec.get("base_url", "https://api.deepseek.com"),
            "api_key_env": spec.get("api_key_env", "DEEPSEEK_API_KEY"),
            "temperature": float(spec.get("temperature", 0.2)),
            "max_tokens": int(spec.get("max_tokens", 8192)),
            "stream": True,
            **({"extra_body": dict(spec["agent_extra_body"])} if spec.get("agent_extra_body") else {}),
        }
        planner_cfg = {
            "enabled": True,
            "provider": spec.get("planner_provider", "deepseek"),
            "model": spec.get("planner_model", PLANNER_MODEL),
            "base_url": spec.get("planner_base_url", "https://api.deepseek.com"),
            "api_key_env": spec.get("planner_api_key_env", "DEEPSEEK_API_KEY"),
            "temperature": float(spec.get("planner_temperature", spec.get("temperature", 0.2))),
            "max_tokens": int(spec.get("planner_max_tokens", 8192)),
            "timeout_s": 120,
            "stream": True,
            **({"extra_body": dict(spec["planner_extra_body"])} if spec.get("planner_extra_body") else {}),
        }
    return {
        "episode_id": blind_episode_id(guided_id, seed, "oracle", variant=variant),
        "task": f"tasks/{b_id}/task.json",
        "agent": agent_cfg,
        "planner": planner_cfg,
        "tool_profile": "oracle",
        "gate_mode": "scripted_user",
        "gate_policy_id": "lenient",
        "limits": limits,
        "sampling": {"hz": 50},
        "tools": list(task["tools"]),
        "seed": seed,
        "parallelism": 1,
    }


def ensure_blind_episode(
    guided_id: str,
    seed: int,
    *,
    variant: str = "deepseek",
    code_root: Path = CODE_ROOT,
    force: bool = False,
) -> Path:
    ep_id = blind_episode_id(guided_id, seed, "oracle", variant=variant)
    ep_path = code_root / "episodes" / f"{ep_id}.yaml"
    if ep_path.is_file() and not force:
        return ep_path
    cfg = build_blind_episode_cfg(guided_id, seed, variant=variant, code_root=code_root)
    ep_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return ep_path


def guided_episode_id(guided_task_id: str, seed: int, profile: str = "oracle") -> str:
    return f"{guided_task_id}-guided-s{seed}-{profile}"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_blind_assets(
    code_root: Path = CODE_ROOT,
    tasks: tuple[str, ...] = RESEARCH_TASKS,
    seeds: tuple[int, ...] = (0, 1),
) -> dict[str, Any]:
    """Build sibling Blind tasks and episode YAML configs without altering Guided tasks."""
    built_tasks: list[str] = []
    built_episodes: list[str] = []
    for guided_id in tasks:
        guided_dir = code_root / "tasks" / guided_id
        guided_task = json.loads((guided_dir / "task.json").read_text(encoding="utf-8"))
        b_id = blind_task_id(guided_id)
        blind_dir = code_root / "tasks" / b_id
        blind_init = blind_dir / "initial"
        if blind_init.exists():
            shutil.rmtree(blind_init)
        blind_init.mkdir(parents=True, exist_ok=True)

        guided_init = guided_dir / "initial"
        for sub in ("data", "paper"):
            shutil.copytree(guided_init / sub, blind_init / sub)
        for sub in ("analysis", "figures", "report", "gates"):
            dest = blind_init / sub
            dest.mkdir(parents=True, exist_ok=True)
            gitkeep = guided_init / sub / ".gitkeep"
            if gitkeep.is_file():
                shutil.copy2(gitkeep, dest / ".gitkeep")

        readme_bytes = BLIND_READMES[guided_id].replace("\r\n", "\n").encode("utf-8")
        (blind_init / "README.md").write_bytes(readme_bytes)
        readme_sha = _sha256_bytes(readme_bytes)

        checks = copy.deepcopy(guided_task["success_check"])
        updated_readme_check = False
        for check in checks:
            if check.get("name") == "readme_unchanged" and check.get("type") == "file_sha256":
                check["sha256"] = readme_sha
                updated_readme_check = True
        if not updated_readme_check:
            raise AssertionError(f"{guided_id}: missing readme_unchanged file_sha256 check")

        blind_task = {
            "task_id": b_id,
            "version": "0.2",
            "family": guided_task.get("family", "complex_task"),
            "source": guided_task.get("source", "synthetic"),
            "license": guided_task.get("license", "CC-BY-4.0"),
            "state_scope": guided_task.get("state_scope", "episode_local"),
            "min_resource_tier": guided_task.get("min_resource_tier", "T0"),
            "blind_of": guided_id,
            "prompt": BLIND_PROMPTS[guided_id],
            "initial_state": {"source": f"tasks/{b_id}/initial"},
            "tools": list(guided_task["tools"]),
            "plan_track": bool(guided_task.get("plan_track", True)),
            "success_check": checks,
            "budget": copy.deepcopy(guided_task["budget"]),
        }
        (blind_dir / "task.json").write_text(
            json.dumps(blind_task, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        built_tasks.append(b_id)

        limits = dict(LIMITS_BY_TASK.get(guided_id, guided_task.get("budget") or {}))
        limits.pop("max_usd", None)
        for seed in seeds:
            for ep_id, task_rel, tools_list in (
                (blind_episode_id(guided_id, seed, "oracle"), f"tasks/{b_id}/task.json", list(blind_task["tools"])),
                (guided_episode_id(guided_id, seed, "oracle"), f"tasks/{guided_id}/task.json", list(guided_task["tools"])),
            ):
                ep_cfg = {
                    "episode_id": ep_id,
                    "task": task_rel,
                    "agent": {
                        "kind": "openai",
                        "model": AGENT_MODEL,
                        "base_url": "https://api.deepseek.com",
                        "api_key_env": "DEEPSEEK_API_KEY",
                        "temperature": 0.2,
                        "max_tokens": 8192,
                        "stream": True,
                    },
                    "planner": {
                        "enabled": True,
                        "provider": "deepseek",
                        "model": PLANNER_MODEL,
                        "base_url": "https://api.deepseek.com",
                        "api_key_env": "DEEPSEEK_API_KEY",
                        "temperature": 0.2,
                        "max_tokens": 8192,
                        "timeout_s": 120,
                        "stream": True,
                    },
                    "tool_profile": "oracle",
                    "gate_mode": "scripted_user",
                    "gate_policy_id": "lenient",
                    "limits": limits,
                    "sampling": {"hz": 50},
                    "tools": tools_list,
                    "seed": seed,
                    "parallelism": 1,
                }
                ep_path = code_root / "episodes" / f"{ep_id}.yaml"
                ep_path.write_text(
                    json.dumps(ep_cfg, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                built_episodes.append(ep_id)

    return {"tasks": built_tasks, "episodes": built_episodes}


def audit_hygiene(
    code_root: Path = CODE_ROOT,
    tasks: tuple[str, ...] = RESEARCH_TASKS,
    seeds: tuple[int, ...] = (0, 1),
    check_initial_eval: bool = True,
) -> dict[str, Any]:
    """Validate contracts, forbidden leakage tokens, check parity, and initial determinism."""
    scratch_root = code_root / "runs" / "_blind_verify"
    if check_initial_eval and scratch_root.exists():
        shutil.rmtree(scratch_root, ignore_errors=True)
    rows: list[dict[str, Any]] = []
    try:
        for guided_id in tasks:
            b_id = blind_task_id(guided_id)
            guided_task = json.loads((code_root / "tasks" / guided_id / "task.json").read_text(encoding="utf-8"))
            blind_path = code_root / "tasks" / b_id / "task.json"
            blind_task = json.loads(blind_path.read_text(encoding="utf-8"))
            validate_task(blind_task, source=blind_path)

            guided_readme = (code_root / "tasks" / guided_id / "initial" / "README.md").read_text(encoding="utf-8")
            blind_readme = (code_root / "tasks" / b_id / "initial" / "README.md").read_text(encoding="utf-8")
            forbidden = FORBIDDEN_TOKENS[guided_id]
            guided_hits = [tok for tok in forbidden if tok in guided_readme or tok in guided_task["prompt"]]
            blind_hits = [tok for tok in forbidden if tok in blind_readme or tok in blind_task["prompt"]]
            if blind_hits:
                raise AssertionError(f"{b_id}: forbidden leakage tokens remain: {blind_hits}")

            g_checks = [c for c in guided_task["success_check"] if c.get("name") != "readme_unchanged"]
            b_checks = [c for c in blind_task["success_check"] if c.get("name") != "readme_unchanged"]
            if g_checks != b_checks:
                raise AssertionError(f"{b_id}: non-readme success_check differs from {guided_id}")

            for seed in seeds:
                for ep_id in (blind_episode_id(guided_id, seed), guided_episode_id(guided_id, seed)):
                    ep_path = code_root / "episodes" / f"{ep_id}.yaml"
                    ep = json.loads(ep_path.read_text(encoding="utf-8"))
                    validate_episode(ep, source=ep_path)

            det_ok = True
            init_status = None
            if check_initial_eval:
                ws = scratch_root / b_id
                _copy_initial(code_root / "tasks" / b_id / "initial", ws)
                first = Evaluator(blind_task["success_check"], ws).run()
                _copy_initial(code_root / "tasks" / b_id / "initial", ws)
                second = Evaluator(blind_task["success_check"], ws).run()
                det_ok = (first["status"], first["score"]) == (second["status"], second["score"])
                init_status = first["status"]
                if not det_ok or init_status == "pass":
                    raise AssertionError(f"{b_id}: initial evaluation invalid ({init_status}, det={det_ok})")

            rows.append({
                "guided_task_id": guided_id,
                "blind_task_id": b_id,
                "guided_leak_tokens_present": guided_hits,
                "blind_leak_tokens_present": blind_hits,
                "non_readme_checks_identical": True,
                "initial_status": init_status,
                "deterministic": det_ok,
            })
    finally:
        if check_initial_eval and scratch_root.exists():
            shutil.rmtree(scratch_root, ignore_errors=True)
    return {"ok": True, "tasks": rows}


def _run_episode_ids(
    episode_ids: list[str],
    code_root: Path = CODE_ROOT,
    force: bool = False,
) -> list[dict[str, Any]]:
    load_dotenv(code_root / ".env")
    results: list[dict[str, Any]] = []
    for ep_id in episode_ids:
        ep_path = code_root / "episodes" / f"{ep_id}.yaml"
        run_dir = code_root / "runs" / ep_id
        if (run_dir / "eval.json").is_file() and not force:
            results.append({"run_id": ep_id, "action": "skipped-existing"})
            continue
        res = run_episode(ep_path, runs_dir=code_root / "runs", force=force)
        ev = res.get("eval") or {}
        results.append({
            "run_id": ep_id,
            "action": "ran",
            "status": ev.get("status"),
            "score": ev.get("score"),
            "tokens": res.get("tokens"),
        })
    return results


def run_blind_episodes(
    code_root: Path = CODE_ROOT,
    tasks: tuple[str, ...] = RESEARCH_TASKS,
    seeds: tuple[int, ...] = (0, 1),
    variant: str = "deepseek",
    force: bool = False,
) -> list[dict[str, Any]]:
    if variant != "deepseek":
        for seed in seeds:
            for gid in tasks:
                ensure_blind_episode(gid, seed, variant=variant, code_root=code_root, force=force)
    ep_ids = [blind_episode_id(gid, seed, variant=variant) for seed in seeds for gid in tasks]
    return _run_episode_ids(ep_ids, code_root=code_root, force=force)


def run_guided_episodes(
    code_root: Path = CODE_ROOT,
    tasks: tuple[str, ...] = RESEARCH_TASKS,
    seeds: tuple[int, ...] = (0, 1),
    force: bool = False,
) -> list[dict[str, Any]]:
    ep_ids = [guided_episode_id(gid, seed) for seed in seeds for gid in tasks]
    return _run_episode_ids(ep_ids, code_root=code_root, force=force)


def build_report(
    code_root: Path = CODE_ROOT,
    runs_root: Path | None = None,
    tasks: tuple[str, ...] = RESEARCH_TASKS,
    seeds: tuple[int, ...] = (0, 1),
    variant: str = "deepseek",
) -> dict[str, Any]:
    runs_dir = runs_root or (code_root / "runs")
    hygiene = audit_hygiene(code_root=code_root, tasks=tasks, seeds=seeds, check_initial_eval=False)
    if variant == "deepseek":
        use_contemp_guided = any((runs_dir / guided_episode_id(gid, seed)).is_dir() for seed in seeds for gid in tasks)
        guided_arm = "guided_contemporaneous" if use_contemp_guided else "pilot_historical"
    else:
        use_contemp_guided = True
        guided_arm = f"modelcmp_{variant}"
    pairs: list[dict[str, Any]] = []
    guided_rows: list[dict[str, Any]] = []
    blind_rows: list[dict[str, Any]] = []
    for seed in seeds:
        for guided_id in tasks:
            if variant == "deepseek":
                g_id = guided_episode_id(guided_id, seed) if use_contemp_guided else f"{guided_id}-pilot-s{seed}-oracle"
            else:
                g_id = cmp_episode_id(guided_id, variant, seed=seed, profile="oracle")
            b_id = blind_episode_id(guided_id, seed, variant=variant)
            g_col = pilot_report.collect_run_dir(runs_dir / g_id) if (runs_dir / g_id).is_dir() else None
            b_col = pilot_report.collect_run_dir(runs_dir / b_id) if (runs_dir / b_id).is_dir() else None
            g_row = g_col["row"] if g_col else None
            b_row = b_col["row"] if b_col else None
            if g_row:
                guided_rows.append(g_row)
            if b_row:
                blind_rows.append(b_row)
            pairs.append({
                "task_id": guided_id,
                "seed": seed,
                "guided_run_id": g_id,
                "blind_run_id": b_id,
                "guided": g_row,
                "blind": b_row,
            })

    def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        passed = [r for r in rows if r.get("status") == "pass"]
        all_toks = [float(r["tokens"]) for r in rows if r.get("tokens") is not None]
        return {
            "runs_present": len(rows),
            "pass_count": len(passed),
            "pass_rate": round(len(passed) / len(rows), 4) if rows else None,
            "mean_tokens_pass": round(sum(r["tokens"] for r in passed) / len(passed), 2) if passed else None,
            "mean_tokens_all": round(sum(all_toks) / len(all_toks), 2) if all_toks else None,
            "mean_steps_pass": round(sum(r["steps"] for r in passed) / len(passed), 2) if passed else None,
            "mean_plan_coverage_pass": (
                round(sum(r["plan_coverage"] for r in passed if r.get("plan_coverage") is not None) / len(passed), 4)
                if passed else None
            ),
            "mean_rework_exec_pass": (
                round(sum(float(r.get("rework_execution_count") or 0) for r in passed) / len(passed), 2)
                if passed else None
            ),
            "mean_rework_inter_pass": (
                round(sum(float(r.get("rework_interaction_count") or 0) for r in passed) / len(passed), 2)
                if passed else None
            ),
        }

    report = {
        "schema_version": "blind_vs_guided.v1",
        "variant": variant,
        "guided_arm": guided_arm,
        "tasks": list(tasks),
        "seeds": list(seeds),
        "hygiene": hygiene["tasks"],
        "summary": {
            "guided": _summarize(guided_rows),
            "blind": _summarize(blind_rows),
        },
        "pairs": pairs,
    }
    return report


def build_cross_family_report(
    code_root: Path = CODE_ROOT,
    runs_root: Path | None = None,
    variants: tuple[str, ...] = ("deepseek", "qwen35flash", "kimi32flash"),
    tasks: tuple[str, ...] = RESEARCH_TASKS,
    seeds: tuple[int, ...] = (0, 1),
) -> dict[str, Any]:
    families: dict[str, Any] = {}
    for var in variants:
        rep = build_report(code_root=code_root, runs_root=runs_root, tasks=tasks, seeds=seeds, variant=var)
        g = rep["summary"]["guided"]
        b = rep["summary"]["blind"]
        tok_delta_pct = (
            round((b["mean_tokens_pass"] - g["mean_tokens_pass"]) / g["mean_tokens_pass"] * 100.0, 2)
            if g.get("mean_tokens_pass") and b.get("mean_tokens_pass") else None
        )
        all_delta_pct = (
            round((b["mean_tokens_all"] - g["mean_tokens_all"]) / g["mean_tokens_all"] * 100.0, 2)
            if g.get("mean_tokens_all") and b.get("mean_tokens_all") else None
        )
        matched = [
            p for p in rep["pairs"]
            if p.get("guided") and p.get("blind")
            and p["guided"].get("status") == "pass" and p["blind"].get("status") == "pass"
            and p["guided"].get("tokens") is not None and p["blind"].get("tokens") is not None
        ]
        paired_g = round(sum(float(p["guided"]["tokens"]) for p in matched) / len(matched), 2) if matched else None
        paired_b = round(sum(float(p["blind"]["tokens"]) for p in matched) / len(matched), 2) if matched else None
        paired_delta_pct = (
            round((paired_b - paired_g) / paired_g * 100.0, 2)
            if paired_g and paired_b is not None else None
        )
        families[var] = {
            "label": "DeepSeek-Flash" if var == "deepseek" else str(VARIANTS[var]["label"]),
            "guided": g,
            "blind": b,
            "token_delta_pct": tok_delta_pct,
            "all_runs_token_delta_pct": all_delta_pct,
            "paired_pass_n": len(matched),
            "paired_guided_mean_tokens": paired_g,
            "paired_blind_mean_tokens": paired_b,
            "paired_token_delta_pct": paired_delta_pct,
            "pairs": rep["pairs"],
        }
    return {
        "schema_version": "blind_vs_guided_cross_family.v1",
        "variants": list(variants),
        "tasks": list(tasks),
        "seeds": list(seeds),
        "families": families,
    }


def render_cross_family_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# 跨家族 L1 去提示泄露审计对比报告（Blind vs Guided）",
        "",
        f"- 家族：{', '.join(report['variants'])}；任务：4 道实证科研题 × Seeds {report['seeds']}（每家族 8 对）。",
        "",
        "## 1. 跨家族汇总",
        "",
        "| 家族臂 | 组别 | 已有/预期 | 通过数 | 通过率 | 成功均值 Tokens | 全量均值 Tokens | 同题成功配对 Δ% (n) | 全量8题均值 Δ% | 成功均值步数 | 计划覆盖率 | 执行层返工 | 交互层返工 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for var in report["variants"]:
        fam = report["families"][var]
        g = fam["guided"]
        b = fam["blind"]
        p_pct = fam.get("paired_token_delta_pct")
        p_str = f"{p_pct:+.2f}% (n={fam.get('paired_pass_n', 0)})" if p_pct is not None else "-"
        a_pct = fam.get("all_runs_token_delta_pct")
        a_str = f"{a_pct:+.2f}%" if a_pct is not None else "-"
        lines.append(
            f"| {fam['label']} | Guided | {g['runs_present']}/8 | {g['pass_count']} | {g['pass_rate']} | {g['mean_tokens_pass']} | {g.get('mean_tokens_all')} | - | - | {g['mean_steps_pass']} | {g['mean_plan_coverage_pass']} | {g['mean_rework_exec_pass']} | {g['mean_rework_inter_pass']} |"
        )
        lines.append(
            f"| {fam['label']} | Blind | {b['runs_present']}/8 | {b['pass_count']} | {b['pass_rate']} | {b['mean_tokens_pass']} | {b.get('mean_tokens_all')} | {p_str} | **{a_str}** | {b['mean_steps_pass']} | {b['mean_plan_coverage_pass']} | {b['mean_rework_exec_pass']} | {b['mean_rework_inter_pass']} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_cross_family_svg(report: dict[str, Any]) -> str:
    variants = report["variants"]
    width = 860
    group_h = 68
    top = 64
    height = top + max(1, len(variants)) * group_h + 48
    max_tok = 1.0
    for var in variants:
        fam = report["families"][var]
        for grp in ("guided", "blind"):
            val = float(fam[grp].get("mean_tokens_pass") or 0.0)
            if val > max_tok:
                max_tok = val
    bar_x = 240
    bar_w = 460
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="24" y="32" font-family="sans-serif" font-size="16" font-weight="bold" fill="#111827">Cross-Family Blind vs. Guided Audit (Passing Mean Tokens)</text>',
        '<rect x="24" y="44" width="12" height="12" fill="#2563eb"/><text x="42" y="54" font-family="sans-serif" font-size="11" fill="#374151">Guided</text>',
        '<rect x="104" y="44" width="12" height="12" fill="#ea580c"/><text x="122" y="54" font-family="sans-serif" font-size="11" fill="#374151">Blind</text>',
    ]
    for idx, var in enumerate(variants):
        fam = report["families"][var]
        y0 = top + idx * group_h
        parts.append(f'<text x="24" y="{y0 + 26}" font-family="sans-serif" font-size="12" font-weight="bold" fill="#111827">{fam["label"]}</text>')
        for g_idx, (grp, color) in enumerate((("guided", "#2563eb"), ("blind", "#ea580c"))):
            val = float(fam[grp].get("mean_tokens_pass") or 0.0)
            w = max(2, int(round(bar_w * (val / max_tok)))) if val > 0 else 2
            yy = y0 + g_idx * 24
            parts.append(f'<rect x="{bar_x}" y="{yy}" width="{bar_w}" height="18" fill="#f3f4f6" rx="3"/>')
            parts.append(f'<rect x="{bar_x}" y="{yy}" width="{w}" height="18" fill="{color}" rx="3"/>')
            label = f"{int(round(val)):,} tok" if val > 0 else "n/a"
            if grp == "blind" and fam.get("token_delta_pct") is not None:
                sign = "+" if fam["token_delta_pct"] >= 0 else ""
                label += f" ({sign}{fam['token_delta_pct']}%)"
            parts.append(f'<text x="{bar_x + bar_w + 10}" y="{yy + 13}" font-family="sans-serif" font-size="11" fill="#374151">{label}</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_markdown(report: dict[str, Any]) -> str:
    g_sum = report["summary"]["guided"]
    b_sum = report["summary"]["blind"]
    guided_label = "Guided (`guided-oracle`, 同期对照)" if report.get("guided_arm") == "guided_contemporaneous" else "Guided (`pilot-oracle`, 历史基线)"
    lines = [
        "# L1 去提示泄露审计报告（Blind vs Guided）",
        "",
        "## 1. 静态提示泄露审计（Prompt & README Hygiene）",
        "",
        "| Guided 任务 | Blind 任务 | Guided 泄露线索命中数 | Blind 残留命中数 | 判分检查项一致 |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for h in report["hygiene"]:
        lines.append(
            f"| `{h['guided_task_id']}` | `{h['blind_task_id']}` | "
            f"{len(h['guided_leak_tokens_present'])} | {len(h['blind_leak_tokens_present'])} | "
            f"{h['non_readme_checks_identical']} |"
        )
    lines.extend([
        "",
        "## 2. Guided vs Blind 运行汇总",
        "",
        "| 组别 | 已有运行数 | 通过数 | 通过率 | 成功均值 tokens | 成功均值步数 | 成功均值计划覆盖率 | 执行层返工均值 | 交互层返工均值 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| {guided_label} | {g_sum['runs_present']} | {g_sum['pass_count']} | {g_sum['pass_rate']} | {g_sum['mean_tokens_pass']} | {g_sum['mean_steps_pass']} | {g_sum['mean_plan_coverage_pass']} | {g_sum.get('mean_rework_exec_pass')} | {g_sum.get('mean_rework_inter_pass')} |",
        f"| Blind (`blind-oracle`) | {b_sum['runs_present']} | {b_sum['pass_count']} | {b_sum['pass_rate']} | {b_sum['mean_tokens_pass']} | {b_sum['mean_steps_pass']} | {b_sum['mean_plan_coverage_pass']} | {b_sum.get('mean_rework_exec_pass')} | {b_sum.get('mean_rework_inter_pass')} |",
        "",
        "## 3. 逐题逐 Seed 配对明细",
        "",
        "| 任务 | Seed | Guided 状态 / tokens | Blind 状态 / tokens |",
        "| --- | ---: | --- | --- |",
    ])
    for pair in report["pairs"]:
        g = pair["guided"]
        b = pair["blind"]
        g_str = f"{g['status']} / {g['tokens']}" if g else "missing"
        b_str = f"{b['status']} / {b['tokens']}" if b else "pending"
        lines.append(f"| `{pair['task_id']}` | {pair['seed']} | {g_str} | {b_str} |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--run-guided", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--report-all", action="store_true")
    parser.add_argument("--variant", choices=("deepseek", "qwen35flash", "kimi32flash"), default="deepseek")
    parser.add_argument("--task", action="append", choices=RESEARCH_TASKS)
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    tasks = tuple(args.task) if args.task else RESEARCH_TASKS
    seeds = tuple(args.seed) if args.seed else (0, 1)

    if args.build:
        built = build_blind_assets(CODE_ROOT, tasks=tasks, seeds=seeds)
        print(json.dumps({"built": built}, ensure_ascii=False, indent=2))
    if args.verify:
        verified = audit_hygiene(CODE_ROOT, tasks=tasks, seeds=seeds, check_initial_eval=True)
        print(json.dumps({"verified": verified}, ensure_ascii=False, indent=2))
    if args.run:
        ran = run_blind_episodes(CODE_ROOT, tasks=tasks, seeds=seeds, variant=args.variant, force=args.force)
        print(json.dumps({"ran": ran}, ensure_ascii=False, indent=2))
    if args.run_guided:
        ran_g = run_guided_episodes(CODE_ROOT, tasks=tasks, seeds=seeds, force=args.force)
        print(json.dumps({"ran_guided": ran_g}, ensure_ascii=False, indent=2))
    if args.report_all:
        cross = build_cross_family_report(CODE_ROOT, tasks=tasks, seeds=seeds)
        out_dir = CODE_ROOT / "runs" / "analysis"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "blind_vs_guided_cross_family.json").write_text(
            json.dumps(cross, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        (out_dir / "blind_vs_guided_cross_family.md").write_text(render_cross_family_markdown(cross), encoding="utf-8")
        (out_dir / "fig8_blind_vs_guided_cross_family.svg").write_text(render_cross_family_svg(cross), encoding="utf-8")
        print(f"wrote {out_dir / 'blind_vs_guided_cross_family.json'}")
        print(f"wrote {out_dir / 'blind_vs_guided_cross_family.md'}")
        print(f"wrote {out_dir / 'fig8_blind_vs_guided_cross_family.svg'}")
    if args.report or not any((args.build, args.verify, args.run, args.run_guided, args.report_all)):
        report = build_report(CODE_ROOT, tasks=tasks, seeds=seeds, variant=args.variant)
        out_dir = CODE_ROOT / "runs" / "analysis"
        out_dir.mkdir(parents=True, exist_ok=True)
        suffix = "" if args.variant == "deepseek" else f"_{args.variant}"
        (out_dir / f"blind_vs_guided{suffix}.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        (out_dir / f"blind_vs_guided{suffix}.md").write_text(render_markdown(report), encoding="utf-8")
        print(f"wrote {out_dir / f'blind_vs_guided{suffix}.json'}")
        print(f"wrote {out_dir / f'blind_vs_guided{suffix}.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
