"""What `langgraph up` starts, read without Docker."""
from langgraph_cli.docker import (DockerCapabilities, Version,
                                  compose_as_dict)

DOCKER = DockerCapabilities(Version(29, 0, 0), Version(5, 0, 0),
                            healthcheck_start_interval=True)

plan = compose_as_dict(DOCKER, port=8123,
                       image="shop-agents:1.4.0")
for name, service in plan["services"].items():
    print(f"{name:19} {service['image']}")
    for key, value in service.get("environment", {}).items():
        if key.endswith("_URI"):
            print(f"    {key} = {value[:44]}")
api = plan["services"]["langgraph-api"]
print("waits for:", ", ".join(api["depends_on"]))
print("health:   ", api["healthcheck"]["test"])
print("ports:    ", api["ports"][0])
