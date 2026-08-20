"""
Alerts & Email Notification Dispatcher for DriftGuard Cost-Aware Mitigation Engine.
Sends real-time MLOps notifications (Email, Webhook JSON payload) when drift & risk exceed economic thresholds.
"""

from typing import Dict, Any, List
import time
import json
import logging
import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

logger = logging.getLogger("driftguard.alerts")


class AlertNotificationDispatcher:
    """Dispatches MLOps alerts and email notifications for high-risk drift mitigation events."""

    def __init__(self, smtp_host: str = "smtp.driftguard.internal", sender_email: str = "alerts@driftguard.io"):
        self.smtp_host = smtp_host
        self.sender_email = sender_email
        self.alert_history: List[Dict[str, Any]] = []

    def _send_real_smtp_email(self, recipients: List[str], subject: str, email_body: str) -> bool:
        """Helper to send a real email using Python's built-in smtplib."""
        smtp_server = os.getenv("SMTP_SERVER")
        smtp_port_str = os.getenv("SMTP_PORT", "587")
        smtp_user = os.getenv("SMTP_USER")
        smtp_password = os.getenv("SMTP_PASSWORD")

        if not smtp_server:
            # Not configured, skip actual network send
            return False

        try:
            port = int(smtp_port_str)
            msg = MIMEMultipart()
            msg['From'] = self.sender_email
            msg['To'] = ", ".join(recipients)
            msg['Subject'] = subject
            msg.attach(MIMEText(email_body, 'plain'))

            # Standard secure SMTP handshake
            server = smtplib.SMTP(smtp_server, port, timeout=10)
            if port == 587:
                server.starttls()
            
            if smtp_user and smtp_password:
                server.login(smtp_user, smtp_password)
                
            server.sendmail(self.sender_email, recipients, msg.as_string())
            server.quit()
            logger.info(f"[Alert Notification] Real email sent successfully via SMTP server: {smtp_server}")
            return True
        except Exception as e:
            logger.error(f"[Alert Notification] Failed to send real email via SMTP server ({smtp_server}): {e}")
            return False

    def dispatch_mitigation_alert(
        self,
        domain: str,
        pdri_score: float,
        eds_score: float,
        mitigation_res: Dict[str, Any],
        recipients: List[str] = None
    ) -> Dict[str, Any]:
        """Dispatches an email alert payload when cost-aware mitigation is triggered."""
        if recipients is None:
            recipients = ["mlops-team@company.com", "oncall-eng@company.com"]

        action = mitigation_res.get("recommended_action", "MONITOR")
        reasoning = mitigation_res.get("reasoning", "")
        cost_miss = mitigation_res.get("expected_cost_miss", 0.0)
        net_benefit = mitigation_res.get("net_economic_benefit", 0.0)

        subject = f"[DRIFTGUARD ALERT] [{domain.upper()}] Action Required: {action} (PDRI: {(pdri_score * 100):.1f}%)"
        
        email_body = (
            f"DRIFTGUARD PREDICTIVE DRIFT ALERT\n"
            f"--------------------------------------------------\n"
            f"Domain: {domain}\n"
            f"PDRI Risk Score: {(pdri_score * 100):.1f}%\n"
            f"Explanation Shift (EDS): {(eds_score * 100):.1f}%\n"
            f"Recommended Action: {action}\n"
            f"Expected Failure Loss (C_miss): ${cost_miss:,.2f}\n"
            f"Estimated Net Economic Savings: ${net_benefit:,.2f}\n"
            f"Reasoning: {reasoning}\n"
            f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}\n"
            f"--------------------------------------------------\n"
        )

        # Try sending a real email first (if configured in environment variables)
        real_sent = self._send_real_smtp_email(recipients, subject, email_body)

        alert_record = {
            "id": f"ALT-{int(time.time() * 1000)}",
            "timestamp": time.time(),
            "domain": domain,
            "pdri_score": pdri_score,
            "eds_score": eds_score,
            "action": action,
            "recipients": recipients,
            "subject": subject,
            "email_body": email_body,
            "status": "SENT" if real_sent else "SIMULATED"
        }

        self.alert_history.append(alert_record)
        
        if not real_sent:
            logger.info(f"[Alert Notification] [SIMULATION] Saved alert payload to history: {subject}")
            
        return alert_record

    def get_alert_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Returns recent alert history logs."""
        return self.alert_history[-limit:]

