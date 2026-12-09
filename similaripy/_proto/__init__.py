"""The server's proto compiled for `similaripy.client.Client(transport="grpc")`:
`recommender.binpb`, a FileDescriptorSet of
`crates/similaripy-server/proto/similaripy/v1/recommender.proto`, loaded
into a private descriptor pool (no generated code: nothing in protobuf's
default pool to clash with a user's own stubs). Never edit it, regenerate it
(client.yml checks it):

    uvx --python 3.12 --from grpcio-tools==1.62.3 python -m grpc_tools.protoc \
        -Icrates/similaripy-server/proto --descriptor_set_out=similaripy/_proto/recommender.binpb \
        similaripy/v1/recommender.proto
"""
