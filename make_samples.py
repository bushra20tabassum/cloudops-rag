"""Creates one original, non-confidential sample file of each type (PDF, DOCX, TXT, CSV)."""
from pathlib import Path
import pymupdf as fitz, pandas as pd
from docx import Document

OUT = Path(__file__).parent / "sample_docs"; OUT.mkdir(exist_ok=True)

# PDF
pdf = fitz.open(); page = pdf.new_page()
page.insert_text((55, 65), "Cloud Deployment Guide", fontsize=18)
rc = page.insert_textbox(fitz.Rect(55, 100, 540, 780), """
A deployment makes an application available in a target environment. A basic Python deployment includes preparing the application, installing dependencies, configuring environment variables, running tests and starting the application.

A Docker image is a packaged template containing application code and dependencies. A Docker container is a running instance of an image. Containers help keep environments consistent between development and deployment.

If a container repeatedly exits, inspect its logs and status. Common causes include an incorrect startup command, missing environment variables, unavailable dependencies or an application error. Do not put passwords or API keys inside an image or source code.

A CI/CD pipeline automates steps such as checking out code, installing packages, running tests, building an artifact and deploying it. Investigate the first failing step in the job log before changing configuration.
""", fontsize=11)
assert rc >= 0, "PDF text overflowed the page"
pdf.save(OUT / "cloud_deployment_guide.pdf"); pdf.close()

# DOCX
d = Document(); d.add_heading("Docker and Kubernetes Handbook", 0)
for h, p in [
 ("Docker basics", "Docker packages an application and its dependencies into an image. A container is a running instance of that image. Images are built from a Dockerfile."),
 ("Troubleshooting", "When a container stops unexpectedly, inspect its status and logs. Check the startup command, environment variables, mounted files, network dependencies and application error messages."),
 ("Kubernetes basics", "Kubernetes manages containerized workloads across a cluster. A Pod is the smallest deployable unit and can contain one or more related containers. A Deployment manages replicated Pods and supports rolling updates."),
 ("Safe configuration", "Do not commit secrets to source control. Use the deployment platform's secret management feature and grant applications only the permissions they need.")]:
    d.add_heading(h, level=1); d.add_paragraph(p)
d.save(OUT / "docker_kubernetes_handbook.docx")

# TXT
(OUT / "linux_git_troubleshooting.txt").write_text("""Linux and Git Troubleshooting Notes

Linux permission denied:
This error can occur when the current user lacks required read, write or execute permission. Check the file owner and permissions before making a change. Grant only the access required for the task.

Git merge conflict:
A conflict occurs when Git cannot automatically combine changes. Run git status to identify conflicted files. Review conflict markers, choose the correct content, remove the markers, stage the resolved file and complete the merge.

Git authentication:
If a remote operation is rejected, check the remote URL and use the authentication method supported by the Git hosting service. Never commit access tokens or passwords.

General troubleshooting:
Read the complete error message, identify the failed command or step and make one controlled change at a time.
""", encoding="utf-8")

# CSV (row 1 = header)
pd.DataFrame([
 ("E001","Docker","Container exits immediately","Startup command fails or configuration is missing","Inspect status and logs; verify command and environment variables"),
 ("E002","Linux","Permission denied","Current user lacks required permission","Check owner and permissions; grant required access only"),
 ("E003","Git","Merge conflict","Changes overlap and cannot merge automatically","Run git status and resolve each conflict marker"),
 ("E004","CI/CD","Pipeline job failed","Test, dependency installation or build step failed","Read the first failing job log"),
 ("E005","Kubernetes","Pod is not ready","Startup, probe, image or resource issue","Inspect Pod events, logs and readiness probe"),
], columns=["Error_ID","Technology","Error_Message","Cause","Solution"]).to_csv(OUT / "devops_errors_solutions.csv", index=False)
print("Created:", sorted(p.name for p in OUT.iterdir()))
