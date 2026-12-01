import sys
import io
import contextlib
import logging
import traceback
import smtplib
import datetime
import pytz
from email.mime.text import MIMEText
from email.header import Header
import threading

# エラー通知の設定
SENDER_EMAIL = 'sugakori.88@gmail.com'
RECEIVER_EMAIL = 'aa20112@shibaura-it.ac.jp'
PASSWORD = 'vlakeukffyizbpto'

now = datetime.datetime.now(pytz.timezone('Asia/Tokyo'))
date = "{:04}_{:02}{:02}_{:02}{:02}".format(now.year, now.month, now.day, now.hour, now.minute)

# ログの設定
logging.basicConfig(filename=f'{date}.log', level=logging.INFO, 
                    format='%(asctime)s - %(message)s')

class TeeStdout:
    def __init__(self, stdout):
        self.stdout = stdout
        self.buffer = io.StringIO()

    def write(self, data):
        self.stdout.write(data)
        self.buffer.write(data)

    def flush(self):
        self.stdout.flush()
        self.buffer.flush()

@contextlib.contextmanager
def capture_output():
    old_stdout, old_stderr = sys.stdout, sys.stderr
    tee_stdout, tee_stderr = TeeStdout(sys.stdout), TeeStdout(sys.stderr)
    try:
        sys.stdout, sys.stderr = tee_stdout, tee_stderr
        yield tee_stdout, tee_stderr
    finally:
        sys.stdout, sys.stderr = old_stdout, old_stderr

def send_email(subject, body):
    msg = MIMEText(body, 'plain', 'utf-8')
    msg['Subject'] = Header(subject, 'utf-8')
    msg['From'] = SENDER_EMAIL
    msg['To'] = RECEIVER_EMAIL

    try:
        print("エラー通知メールを送信中......")
        with smtplib.SMTP_SSL('smtp.gmail.com', 465, timeout=10) as server:
            server.login(SENDER_EMAIL, PASSWORD)
            server.sendmail(SENDER_EMAIL, RECEIVER_EMAIL, msg.as_string())
        print("エラー通知メールを送信しました。")
    except Exception as e:
        print(f"メール送信中にエラーが発生しました: {str(e)}")

def send_error_email(error_message):
    subject = '850 Experiment Systemでエラーが発生しました'
    body = f"アプリケーション実行中に以下のエラーが発生しました：\n\n{error_message}"
    threading.Thread(target=send_email, args=(subject, body)).start()

def execute_with_logger(func, *args, **kwargs):
    with capture_output() as (out, err):
        try:
            result = func(*args, **kwargs)
            stdout_output = out.buffer.getvalue()
            stderr_output = err.buffer.getvalue()
            return result
        except Exception as e:
            stdout_output = out.buffer.getvalue()
            stderr_output = err.buffer.getvalue()
            error_message = traceback.format_exc()
            full_error_message = (
                f"標準出力:\n{stdout_output}\n\n"
                f"標準エラー出力:\n{stderr_output}\n\n"
                f"トレースバック:\n{error_message}"
            )
            
            logging.error(full_error_message)
            send_error_email(full_error_message)
            return None