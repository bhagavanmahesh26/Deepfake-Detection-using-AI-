import io
import os
import pytest
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from app import app

@pytest.fixture
def client():
    app.config['TESTING'] = True
    client = app.test_client()
    yield client

def test_index(client):
    rv = client.get('/')
    assert rv.status_code == 200
    assert b'Deepfake Video Detection' in rv.data

def test_detect_no_file(client):
    rv = client.post('/detect', data={})
    assert rv.status_code == 400
    assert b'No video file provided' in rv.data

def test_detect_empty_file(client):
    data = {
        'video': (io.BytesIO(b''), '')
    }
    rv = client.post('/detect', data=data, content_type='multipart/form-data')
    assert rv.status_code == 400
    assert b'No video selected' in rv.data

def test_detect_invalid_file(client):
    data = {
        'video': (io.BytesIO(b'not a video'), 'test.txt')
    }
    rv = client.post('/detect', data=data, content_type='multipart/form-data')
    # Should return 500 or error JSON
    assert rv.status_code in (400, 500)
    assert b'error' in rv.data.lower()

# Note: For full integration test with real video, a sample video file path is needed.
# This test is a placeholder and should be updated with a real video file for full coverage.
def test_detect_valid_video_placeholder(client):
    # Replace 'sample_video.mp4' with a real test video file path if available
    video_path = 'tests/sample_video.mp4'
    if os.path.exists(video_path):
        with open(video_path, 'rb') as f:
            data = {
                'video': (f, 'sample_video.mp4')
            }
            rv = client.post('/detect', data=data, content_type='multipart/form-data')
            assert rv.status_code == 200
            assert b'result' in rv.data.lower()
    else:
        pytest.skip("Sample video file not found, skipping integration test.")
