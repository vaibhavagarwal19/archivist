import json

import requests
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models.document import Document
from app.models.report import Report
from app.models.user import User
from app.models.workflow_action import WorkflowAction
from app.schemas.chat import ToolCallRecord


class InternalActionService:
    def get_data(self, db: Session, owner: User, metric: str) -> ToolCallRecord:
        document_count = db.scalar(
            select(func.count()).select_from(Document).where(Document.owner_id == owner.id)
        ) or 0
        report_count = db.scalar(
            select(func.count()).select_from(Report).where(Report.owner_id == owner.id)
        ) or 0
        recent_documents = db.scalars(
            select(Document.file_name)
            .where(Document.owner_id == owner.id)
            .order_by(Document.created_at.desc())
            .limit(3)
        ).all()

        payload = {
            "metric": metric,
            "document_count": int(document_count),
            "report_count": int(report_count),
            "recent_documents": recent_documents,
        }
        output = (
            f"Internal data snapshot for '{metric}': "
            f"{document_count} document(s), {report_count} report(s), "
            f"recent documents={', '.join(recent_documents) if recent_documents else 'none'}."
        )
        self._record_action(
            db,
            owner,
            action_type="get_data",
            title=f"Data lookup for {metric[:80]}",
            input_payload={"metric": metric},
            output_payload=payload,
        )
        return ToolCallRecord(
            name="get_data",
            args={"source": "internal-app-db", "metric": metric},
            output=output,
        )

    def create_ticket(self, db: Session, owner: User, team: str, issue: str, priority: str) -> ToolCallRecord:
        settings = get_settings()
        token = settings.github_token.strip()
        repo = settings.github_repo.strip()
        payload = {"team": team, "issue": issue, "priority": priority}

        if not token or not repo:
            action = self._record_action(
                db,
                owner,
                action_type="create_ticket",
                title=f"[Dry-run] {team.title()} ticket",
                input_payload=payload,
                output_payload={
                    **payload,
                    "mode": "dry_run",
                    "ticket_status": "dry_run",
                    "reason": "GITHUB_TOKEN or GITHUB_REPO is not configured.",
                },
            )
            return ToolCallRecord(
                name="create_ticket",
                args={**payload, "mode": "dry_run"},
                output=(
                    f"[Dry-run] Ticket #{action.id} recorded locally for team={team} "
                    f"priority={priority} (set GITHUB_TOKEN and GITHUB_REPO for live GitHub Issues): {issue}"
                ),
            )

        issue_title = f"[{priority.upper()}][{team}] {issue[:120]}"
        issue_body = (
            f"**Team:** {team}\n"
            f"**Priority:** {priority}\n"
            f"**Requested by:** {owner.email}\n\n"
            f"### Description\n{issue}\n"
        )
        labels = [label for label in [team.strip().lower(), f"priority:{priority.strip().lower()}"] if label]
        url = f"{settings.github_api_base_url.rstrip('/')}/repos/{repo}/issues"
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        response = requests.post(
            url,
            json={"title": issue_title, "body": issue_body, "labels": labels},
            headers=headers,
            timeout=15,
        )
        if not response.ok:
            try:
                detail = response.json().get("message") or response.text
            except Exception:
                detail = response.text
            self._record_action(
                db,
                owner,
                action_type="create_ticket",
                title=f"[Failed] {team.title()} ticket",
                input_payload=payload,
                output_payload={
                    **payload,
                    "mode": "github",
                    "repo": repo,
                    "status_code": response.status_code,
                    "error": detail,
                },
                status="failed",
            )
            raise RuntimeError(f"GitHub Issues API error ({response.status_code}): {detail}")

        data = response.json()
        issue_number = data.get("number")
        issue_url = data.get("html_url", "")
        self._record_action(
            db,
            owner,
            action_type="create_ticket",
            title=issue_title[:255],
            input_payload=payload,
            output_payload={
                **payload,
                "mode": "github",
                "repo": repo,
                "issue_number": issue_number,
                "issue_url": issue_url,
                "ticket_status": "open",
            },
        )
        return ToolCallRecord(
            name="create_ticket",
            args={**payload, "mode": "github", "repo": repo},
            output=f"GitHub Issue #{issue_number} created ({issue_url}) for team={team} priority={priority}.",
        )

    def send_email(
        self,
        db: Session,
        owner: User,
        recipient: str,
        subject: str,
        body: str,
    ) -> ToolCallRecord:
        payload = {"recipient": recipient, "subject": subject, "body": body}
        action = self._record_action(
            db,
            owner,
            action_type="send_email",
            title=subject[:255] or "Workflow email",
            input_payload=payload,
            output_payload={**payload, "delivery_status": "queued"},
        )
        return ToolCallRecord(
            name="send_email",
            args=payload,
            output=f"Email #{action.id} queued to {recipient} with subject '{subject}'.",
        )

    def _record_action(
        self,
        db: Session,
        owner: User,
        action_type: str,
        title: str,
        input_payload: dict,
        output_payload: dict,
        status: str = "completed",
    ) -> WorkflowAction:
        action = WorkflowAction(
            action_type=action_type,
            title=title,
            status=status,
            input_payload=json.dumps(input_payload, ensure_ascii=True),
            output_payload=json.dumps(output_payload, ensure_ascii=True),
            owner_id=owner.id,
        )
        db.add(action)
        db.commit()
        db.refresh(action)
        return action
