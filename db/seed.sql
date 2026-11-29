-- ═══ 种子数据：运动注册表（运动 = 数据行，非枚举；新增运动只需 INSERT 一行） ═══
--
-- 这里只放**中性骨架**，不放任何人的个人组合：
--   run      —— 引擎的核心项目（质量课/长距离/配速锚点都围绕它，见 docs/sport_knowledge.md）
--   strength —— 通用支撑项目（模板里的支撑槽位用它）
--   other    —— 未分类活动（设备同步时映射不到项目的活动落到这里，不参与排课）
--
-- 用户真实组合由 `save_sport_registry`（对话）或
-- `python main.py onboarding --sports '{json}'` 整表替换，替换后本文件的内容全部作废。
-- 目标占比 0.8/0.2/0.0 只是「跑步为主 + 力量为辅」的默认骨架，不是对该用户的判断。
INSERT INTO sport_registry
(sport_id, display_name, family, role, load_path, pattern, priority,
 goal_text, goal_date, weekly_sessions_min, weekly_sessions_max,
 maintenance_floor_sessions, target_load_share, mesocycle_state, obs_state, active, created_at)
VALUES
('run',      '跑步', 'run_family',   'primary', 'srpe+hr_cross', 'lower_impact',      1, NULL, NULL, 3, 6, 3, 0.80, 'progression', 'active', 1, datetime('now')),
('strength', '力量', 'strength',     'support', 'srpe',          'exercise_level',    2, NULL, NULL, 1, 3, 1, 0.20, 'maintenance', 'active', 1, datetime('now')),
('other',    '其他', 'unclassified', NULL,      'srpe',          'unclassified',      3, NULL, NULL, 0, 0, 0, 0.00, 'maintenance', 'observation', 1, datetime('now'));
