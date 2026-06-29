#!/usr/bin/env bash
# text2sql-agent-mvp 一键启动脚本
# 默认端口 8788，避开 text2sql-mvp 的 8777
set -euo pipefail

cd "$(dirname "$0")"

# 加载 .env.local
if [ -f .env.local ]; then
    set -a
    . ./.env.local
    set +a
elif [ -f .env.example ]; then
    echo "[start.sh] 未找到 .env.local，使用 .env.example 作为默认配置"
    set -a
    . ./.env.example
    set +a
fi

# 检查 text2sql-mvp 是否存在
if [ ! -d "${TEXT2SQL_PROJECT_ROOT:-.}" ]; then
    echo "[start.sh] 警告：TEXT2SQL_PROJECT_ROOT (${TEXT2SQL_PROJECT_ROOT:-}) 不是有效目录"
    echo "请在 .env.local 中设置正确的 text2sql-mvp 仓库路径"
fi

# 确保 audit 目录存在
mkdir -p "$(dirname "${AGENT_AUDIT_DB_PATH:-./audit/agent_audit.sqlite3}")"

# 启动 uvicorn
HOST="${AGENT_WEB_HOST:-127.0.0.1}"
PORT="${AGENT_WEB_PORT:-8788}"

echo "[start.sh] 启动 Agent Web 界面: http://${HOST}:${PORT}/chat"
exec python -m uvicorn text2sql_agent_web.main:app \
    --host "$HOST" \
    --port "$PORT" \
    --reload \
    --reload-dir apps/web/src \
    --reload-dir packages/agent_core/src \
    --log-level info