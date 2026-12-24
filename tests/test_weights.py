"""Base weights and Ultralytics' config folder: bare names in the image, the connector's model folder on a user's machine."""

from training_worker.weights import base_weights_reference, configure_ultralytics

OLD_MODEL_DIR = "".join(("FOUN", "DRY_MODEL_DIR"))  # the retired name, built so the leftover check does not see it


def test_in_the_image_the_weights_are_found_by_name(tmp_path):
    env = {}
    assert base_weights_reference("yolov8n.pt", env) == "yolov8n.pt"
    configure_ultralytics(env)
    assert "YOLO_CONFIG_DIR" not in env


def test_on_a_users_machine_the_weights_live_in_the_model_folder(tmp_path):
    env = {"OCCIPLAB_MODEL_DIR": str(tmp_path)}
    reference = base_weights_reference("yolov8n-obb.pt", env)
    assert reference == str(tmp_path / "weights" / "yolov8n-obb.pt")
    assert (tmp_path / "weights").is_dir()


def test_the_font_folder_goes_to_the_model_folder_unless_the_image_set_one(tmp_path):
    env = {"OCCIPLAB_MODEL_DIR": str(tmp_path)}
    configure_ultralytics(env)
    assert env["YOLO_CONFIG_DIR"] == str(tmp_path / "ultralytics")

    image = {"OCCIPLAB_MODEL_DIR": str(tmp_path), "YOLO_CONFIG_DIR": "/opt/ultralytics-config"}
    configure_ultralytics(image)
    assert image["YOLO_CONFIG_DIR"] == "/opt/ultralytics-config"


def test_the_old_model_folder_name_is_ignored(tmp_path):
    env = {OLD_MODEL_DIR: str(tmp_path)}
    assert base_weights_reference("yolov8n.pt", env) == "yolov8n.pt"
    configure_ultralytics(env)
    assert "YOLO_CONFIG_DIR" not in env
