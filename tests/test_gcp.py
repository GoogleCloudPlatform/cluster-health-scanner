# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import threading
import unittest
from unittest import mock
from chs.utils.gcp import query_gce_instances_info
from chs.exceptions import ChsSchedulerException
from google.api_core.exceptions import GoogleAPICallError
from google.auth.exceptions import DefaultCredentialsError, GoogleAuthError
from google.cloud import compute_v1


class TestGcpUtils(unittest.TestCase):
    @mock.patch("google.cloud.compute_v1.InstancesClient")
    def test_query_gce_instances_info_success(self, mock_client_class):
        mock_client = mock.MagicMock()
        mock_client_class.return_value = mock_client

        mock_instance1 = mock.MagicMock()
        mock_instance1.name = "node1"
        mock_instance1.machine_type = (
            "zones/us-central1-a/machineTypes/a3-megagpu-8g"
        )
        mock_instance1.id = 12345
        mock_instance1.resource_status = compute_v1.ResourceStatus(
            physical_host_topology={"block": "b", "subblock": "s", "host": "h"}
        )

        mock_instances_in_zone = mock.MagicMock()
        mock_instances_in_zone.instances = [mock_instance1]

        # page_result is an iterable of (zone, instances_in_zone)
        mock_client.aggregated_list.return_value = [
            ("zones/us-central1-a", mock_instances_in_zone)
        ]

        result = query_gce_instances_info("my-project", ["node1"])

        self.assertIn("node1", result)
        self.assertEqual(result["node1"]["machine_type"], "a3-megagpu-8g")
        self.assertEqual(result["node1"]["instance_id"], "12345")
        self.assertEqual(result["node1"]["zone"], "us-central1-a")
        self.assertNotIn("physical_host", result["node1"])

        # Verify batching (filter string)
        mock_client.aggregated_list.assert_called_once()
        request = mock_client.aggregated_list.call_args.kwargs["request"]
        self.assertEqual(request.project, "my-project")
        self.assertIn('name = "node1"', request.filter)

    @mock.patch("google.cloud.compute_v1.InstancesClient")
    def test_query_gce_instances_info_topology(self, mock_client_class):
        machine_type = "zones/us-central1-a/machineTypes/ct6e-standard-4t"
        topology = {"block": "block-a", "subblock": "subblock-b", "host": "h"}
        instances = [
            compute_v1.Instance(
                name="node1",
                machine_type=machine_type,
                id=99999,
                resource_status={
                    "physical_host": "/cl1/rk2/host3",
                    "physical_host_topology": topology,
                },
            ),
            compute_v1.Instance(
                name="node2", machine_type=machine_type, id=88888
            ),
            compute_v1.Instance(
                name="node3",
                machine_type=machine_type,
                id=77777,
                resource_status={"physical_host_topology": topology},
            ),
        ]
        mock_client_class.return_value.aggregated_list.return_value = [
            ("zones/us-central1-a", mock.Mock(instances=instances))
        ]

        result = query_gce_instances_info(
            "my-project", ["node1", "node2", "node3"]
        )

        self.assertEqual(
            result["node1"],
            {
                "machine_type": "ct6e-standard-4t",
                "instance_id": "99999",
                "zone": "us-central1-a",
                "block": "block-a",
                "subblock": "subblock-b",
                "physical_host": "/cl1/rk2/host3",
            },
        )
        self.assertEqual(
            result["node2"],
            {
                "machine_type": "ct6e-standard-4t",
                "instance_id": "88888",
                "zone": "us-central1-a",
            },
        )
        self.assertEqual(
            result["node3"],
            {
                "machine_type": "ct6e-standard-4t",
                "instance_id": "77777",
                "zone": "us-central1-a",
                "block": "block-a",
                "subblock": "subblock-b",
                "physical_host": "/block-a/subblock-b/h",
            },
        )

    @mock.patch("google.cloud.compute_v1.InstancesClient")
    def test_query_gce_instances_info_api_and_auth_errors(
        self, mock_client_class
    ):
        mock_client = mock.MagicMock()
        mock_client_class.return_value = mock_client
        for exc in (
            GoogleAPICallError("API failed"),
            GoogleAuthError("token refresh failed"),
        ):
            mock_client.aggregated_list.side_effect = exc
            with self.assertRaisesRegex(
                ChsSchedulerException, "Failed to query GCE API"
            ):
                query_gce_instances_info("my-project", ["node1"])

        mock_client_class.side_effect = DefaultCredentialsError("no ADC")
        with self.assertRaisesRegex(
            ChsSchedulerException, "Failed to query GCE API"
        ):
            query_gce_instances_info("my-project", ["node1"])

    @mock.patch("google.cloud.compute_v1.InstancesClient")
    def test_query_gce_instances_info_queries_batches_concurrently(
        self, mock_client_class
    ):
        nodes = [f"node{i}" for i in range(400)]
        barrier = threading.Barrier(8, timeout=5)
        threads_by_client = {}

        def aggregated_list(client, request):
            threads_by_client.setdefault(id(client), set()).add(
                threading.get_ident()
            )
            # Each of the 8 batches waits here until all 8 are in flight.
            barrier.wait()
            instances = []
            for name in nodes:
                if f'name = "{name}"' in request.filter:
                    instance = mock.MagicMock()
                    instance.name = name
                    instance.machine_type = "machineTypes/a3-megagpu-8g"
                    instance.id = int(name.removeprefix("node"))
                    instance.resource_status = None
                    instances.append(instance)
            return [("zones/z", mock.MagicMock(instances=instances))]

        def new_client():
            client = mock.MagicMock()
            client.aggregated_list.side_effect = (
                lambda request: aggregated_list(client, request)
            )
            return client

        mock_client_class.side_effect = new_client

        result = query_gce_instances_info("my-project", nodes)

        # requests.Session isn't thread-safe: one client per worker thread.
        self.assertEqual(mock_client_class.call_count, 8)
        self.assertEqual(len(threads_by_client), 8)
        self.assertTrue(
            all(len(threads) == 1 for threads in threads_by_client.values())
        )
        self.assertEqual(sorted(result), sorted(nodes))
        self.assertEqual(result["node399"]["instance_id"], "399")

    @mock.patch("google.cloud.compute_v1.InstancesClient")
    def test_query_gce_instances_info_without_nodes(self, mock_client_class):
        self.assertEqual(query_gce_instances_info("my-project", []), {})
        mock_client_class.return_value.aggregated_list.assert_not_called()


if __name__ == "__main__":
    unittest.main()
