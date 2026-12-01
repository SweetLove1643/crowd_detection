import pyds


def get_surface_from_buffer(gst_buffer, batch_id: int):
    return pyds.get_nvds_buf_surface(hash(gst_buffer), batch_id)
