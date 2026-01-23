# COMP6030 GROUP PROJECT



## Tech Stack
**Backend and Computer Vision**
- Python
- OpenCV
- YOLO (Object detection)

**Web**
- Flask
- HTML / CSS / JavaScript


## Getting Started

### Setup SSH for GitLab
---



#### Set your Git username and email

```bash
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"

```

#### Generate an SSH key pair

1. Open a terminal
2. Run `ssh-keygen` with the key type and an optional comment to help identify the key later:
```bash
ssh-keygen -t ed25519 -C "your-email@example.com"
```

3. Press <kbd>Enter</kbd>. Output similar to the following will be displayed:
```
Generating public/private ed25519 key pair.
Enter file in which to save the key (/home/user/.ssh/id_ed25519):
```

4. Accept the suggested filename and directory by pressing <kbd>Enter</kbd>

5. When prompted for a passphrase, leave it blank:
```
Enter passphrase (empty for no passphrase):
Enter same passphrase again:
```

6. Copy the contents of your public key file:
```bash
cat ~/.ssh/id_ed25519.pub
```

7. Navigate to **SSH Keys** in **User Settings** on GitLab:  
https://git.cs.kent.ac.uk/-/user_settings/ssh_keys

8. Click **Add new key**

9. Paste the copied key and click **Add key**

### Clone the Repository

Using SSH:
```bash
git clone git@git.cs.kent.ac.uk:lj327/comp6030-group-project.git
```

Move into the project directory:
```bash
cd comp6030-group-project
```

### Set up a Python Virtual Environment

macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows
```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Install Dependencies

```
pip install -r requirements.txt
```



