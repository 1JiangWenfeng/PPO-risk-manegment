# ETF行业轮动数据证据与准入报告

日期：2026-11-19。结论：**blocked_evidence；真实开发与评价完整账户均为0**。这是规则策略A的独立研究工程，不接入PPO、HMM、监督训练或显式CVaR层，不替换主工程或旧ETF策略。

## 本轮实际核查

实际使用冻结配置`configs/etf-industry-rotation.json`和证据索引`configs/etf-industry-rotation.evidence.json`。索引的records=0、calendar=0，缺口没有被补写为verified。较早只读检查的来源、核查范围和限制已并入本文附录；本轮没有重新解析任何原始价格或检索新来源。

实际运行ID：`t11-final-development-v3-20261119`，根为`artifacts/etf-industry-rotation/`。`admit/attempt-0001/manifest.json`及`report/attempt-0001/manifest.json`均为blocked_evidence；后者绑定前者，报告文件为`report/attempt-0001/report.md`。没有signals、backtest、audit账户产物，没有冻结清单和真实绩效图。验证时将raw reader换为计数且立即抛错的探针，实际调用0；记录见`artifacts/etf-industry-rotation/t11-validation-v3-20261119/validation.json`。

源清单只读元数据SHA256仍为`fa47d9ef70e5acae2cfd116e0c064fac20eb468499c9e54f500d33b8e8b1e35f`。这只证明清单身份，不代表本轮重新核验2639个行情文件，也不认证清单所述的金融语义。

## 必要证据缺口

| 范围 | 尚需文件或证据 | 对准入的影响 |
| --- | --- | --- |
| 2016—2023出现的982个代码 | 逐产品合同/招募说明、指数与行业变更、有效区间及公开日期，绑定冻结风险组字典 | 无已认证行业池；名称关键词不能替代 |
| 全候选上市、转型、终止及退市覆盖 | 各期交易所总体名册、上市/终止公告、最终清算现金及集合差 | 首末行情行不是上市退市证据，不能排除幸存者偏差 |
| 本地成交额单位与来源 | 供应商导出说明、字段转换链与本地文件绑定 | 表头千元×1000只是研究约定，1000万元门槛未认证 |
| 总回报、复权与历史可得时点 | 供应商算法版本、分红/折算逐事件核验、当时交付及修订记录 | 18:00不能冒充verified；累计复权因子不自动证明无未来修订 |
| 深交所2016—2018及全段版本化日历 | 完整年度公告、临时调整、发布时间与覆盖区间 | 事后完整交易日集合不能支持当时周末信号 |
| 固定国债候选集合，2021年前 | 全候选历史身份、252有效观察、近20完整日金额、单位与因子认证 | 511010有历史上市线索，不足以宣布全候选最大金额选择成功 |

既有SSE开发期日历核对、511010历史材料和原表头均保留为局部线索，未扩大认证范围。空池、缺失日历或未公开日历必须阻断，不自动降低252历史、20日金额、60日窗口、正动量、最多3组、50%上限或固定国债规则。

## 可执行检查

```powershell
D:/python/python.exe scripts/check_etf_rotation_evidence.py
D:/python/python.exe scripts/report_etf_industry_rotation.py --mode development --out artifacts/etf-industry-rotation/<新的唯一运行ID>
```

证据检查与真实报告入口应返回阻断状态（CLI设计退出码2）；真实账户数只有补齐必要证据、开发六账户独立审计、生成冻结后才可能增加。开发2021—2023；2024-01至2026-09为非盲评价，不用于调参。12真实账户是目标，完成数仍0；合成六账户不计入目标。

## 附录：2026-11-18只读来源核查摘要（非本轮新增认证）

此前检查对象为`docs/ETF年度训练准入闭合记录.md`、`docs/ETF数据审计与多资产适用性分析.md`、批准设计、`configs/etf-calendar-development.references.json`及主目录忽略制品`artifacts/etf-ranking/local-admission-readback-20261118/calendar-crosscheck.json`。源清单`artifacts/etf-audit/20261117-v2/source_manifest.csv`实读2639条文件记录，其中2016—2023有1945个，SHA见上文；当时未重新核验所有源文件字节。

此前只读核对了原始`E:/AI+风险管理/数据/ETF数据`的2016首日CSV表头，并仅从2016—2020文件提取三个明确代码的日期与成交额。13列表头含元、手、千元和复权因子，没有行业、跟踪指数或历史公告时间。表头单位不是供应商转换链认证；同类第三方字段亦不能绑定本地导出。

固定国债的独立历史线索：国泰基金2013-03-20页面披露511010于2013-03-25上市、交易代码511010与申赎代码511011，来源为[管理人当日上市信息](https://www.gtfund.com/contents/2013/3/20-41aabf3b11534c378107c4bd3ddd78a1.html)；[管理人2013年度报告](https://static.cninfo.com.cn/finalpage/2014-03-31/63762335.PDF)提供跟踪目标、合同与上市日期。采集于2026-11-18，历史公开日期与采集日期分开，未伪造日内时间。

| 候选代码 | 2021年前本地观察数 | 首末观察 | 最后20条平均成交额（表头×1000，元） |
| --- | ---: | --- | ---: |
| 511010.SH | 1218 | 2016-01-04—2020-12-31 | 70,370,693.20 |
| 511020.SH | 418 | 2019-02-22—2020-12-31 | 162,836.05 |
| 511260.SH | 816 | 2017-08-24—2020-12-31 | 63,291,854.50 |

这三个定向数值只支持候选核查，不是全市场国债选择。511010观察数与已有SSE2016—2020日历数一致，但未逐行认证价格/因子；另外两代码未凭名称认定身份。最后20条观察仍需对齐完整20交易日，不能压缩缺行窗口；没有完整历史候选名册与单位/因子认证，不能宣布D18最大成交额国债选择完成。

日历方面：此前独立SSE公告重建的2016—2023共1945交易日与本地开发日一致，SZSE已有2019—2023交叉来源；2016—2018完整独立年度来源仍缺。局部线索有[深交所2017中秋国庆通知](https://www.szse.cn/disclosure/notice/general/t20170921_502167.html)、[深交所2018劳动节通知](https://www.szse.cn/disclosure/notice/general/t20180419_535000.html)，不能替代完整年度覆盖。2019劳动节调整和2020春节延长必须按发布时间版本使用，不能回填为年初已知。

可继续逐产品收集合同、变更、上市终止与分红折算公告，核验本地成员/收益和逐期名册；先做小池也须披露覆盖与选择限制。现有CSV无法恢复未保存的历史交付/修订日志、无名册的遗漏产品或清算现金，这些仍需外部资料。本文保留这些不可认证结论，不靠创建空记录、填verified或研究时间假设解决。


## 2026-11-19 持久证据入口与v4阻断复核

configs/etf-industry-rotation.evidence.json的audit_reference已改为本文；本文件已入库，附录的来源说明与artifacts/etf-industry-rotation/source-evidence-20261118/evidence-audit.md保留方向不再依赖将清理的scratch。索引字节改变后使用全新运行t11-final-development-v4-20261119，未覆盖v1/v2/v3。

当前真实准入仍blocked_evidence：records=0/calendar=0，raw reader探针调用0，真实账户/冻结0，无绩效图表；没有填充或认证新证据，也未读原始行情。当前工程报告为t11-final-synthetic-v4-20261119/report/attempt-0001/report.md，六个人工账户经过持久化metrics.parquet完整独立审计（full_persisted_metrics），八表五SVG/五PNG只属工程演示。

验收记录t11-validation-v4-20261119/validation.json位于artifacts/etf-industry-rotation/；定向127项通过，无警告。本轮未跑全仓；此前失败、v1/v2/v3和诊断数字保留为历史。数据缺口、非盲评价、敞口差异与不晋升结论均维持。
